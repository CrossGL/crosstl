"""Read-only storage buffers in WebGL 2, as textures of 32-bit words.

A Metal vertex function reads its vertices from ``const device Vertex* vertices [[buffer(0)]]`` and HLSL and GLSL
shaders read tables from a ``StructuredBuffer`` or a ``readonly buffer`` block. WebGL 2 has no storage buffers (GLSL ES
3.00 section 4.3), so its output refused such shaders. It does have unsigned integer textures and ``texelFetch``, which
reads one texel without a sampler (GLSL ES 3.00 section 8.8), so a buffer that is only read becomes a texture:

.. code-block:: glsl

    vertices[id].uv        uniform highp usampler2D vertices;
                           uintBitsToFloat(crossgl_buffer_word(vertices, id * 8u + 4u))

- The texture has the format ``R32UI`` and holds the bytes of the source program's buffer, one little-endian word per
  texel, row after row. The shader asks the texture for its width, so the host chooses it, up to
  ``MAX_TEXTURE_SIZE``, and fills the last row with zeros. Values are laid out by the rules of the buffer's source
  language (:mod:`.narrow_storage`), 8- and 16-bit members included.
- The output lists each such uniform in its ``// crosstl-buffer-textures:`` header, with the buffer it holds and the
  stride of the elements in bytes. The program's ``buffer_textures`` annotation has them until then.
- The texture does not hold the length of the buffer, since its last row may be padded. A program that asks for it gets
  a ``uint`` uniform, the ``length`` of the header's record: how many whole elements of ``stride`` bytes the buffer has.
- A buffer the program writes and an array of buffers are still refused.
"""

from __future__ import annotations

import copy
import json
import re

from .. import ast as A
from ..artifact_contracts import BUFFER_TEXTURE_PREFIX, with_artifact_contract_header
from ..codegen.glsl_unused_resources import GENERATED
from .block_tails import block_of_tail
from .byte_address_buffers import lower_byte_address_buffers
from .memory_pointers import indexed_struct_program
from .narrow_storage import _ByteRewriter, _Planner, _storage_element, _Words
from .rewrite import call, call_name, child_values
from .static_locals import _declared_names, _fresh_name
from .structured_layouts import (
    _QUEUES,
    _SOURCE_RULES,
    StructuredLayoutUnsupportedError,
    _Buffer,
    _is_buffer_array,
    _literal,
    _parse_helpers,
    _word_type,
    declared_layout,
    rewrite_buffers,
)

__all__ = [
    "buffer_texture_records",
    "read_buffers_from_textures",
    "with_buffer_texture_header",
]

ANNOTATION = "buffer_textures"
_READ_WORD = "crossgl_buffer_word"
_LOAD = "crossgl_load_"
_READ_WORD_TEXT = (
    f"uint {_READ_WORD}(usampler2D words, uint index) {{ uint width = uint(textureSize(words, 0).x); "
    "return texelFetch(words, ivec2(int(index % width), int(index / width)), 0).x; }"
)

# How the names of the built-in functions that change an argument begin.
_WRITING_CALLS = (
    "atomic",
    "Interlocked",
    "buffer_store",
    "buffer_append",
    "buffer_consume",
    "modf",
    "frexp",
    "sincos",
    "uaddCarry",
    "usubBorrow",
    "umulExtended",
    "imulExtended",
)
# What a buffer's declaration says and its texture's does not. GLSL ES 3.00 has no bindings, so a texture takes none that
# may be the binding of another texture.
_BUFFER_ATTRIBUTES = (
    "binding",
    "buffer",
    "buffer_layout",
    "constant",
    "group",
    "register",
    "set",
)


def _root(node):
    """The name of the variable that ``node`` is an element or a member of, or ``None``."""
    while True:
        if isinstance(node, A.MemberAccessNode):
            node = node.object_expr
        elif isinstance(node, A.SwizzleNode):
            node = node.vector_expr
        elif isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        else:
            return node.name if isinstance(node, A.IdentifierNode) else None


def _changed_names(program):
    """The names of the variables that ``program`` changes itself or through a built-in function."""
    names, stack = set(), [program]
    while stack:
        node = stack.pop()
        if isinstance(node, A.AssignmentNode):
            names.add(_root(node.target))
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            names.add(_root(node.operand))
        elif isinstance(node, A.FunctionCallNode) and str(call_name(node)).startswith(
            _WRITING_CALLS
        ):
            names.update(map(_root, node.arguments or []))
        stack.extend(child_values(node))
    return names


class _TexturePlanner(_Planner):
    """Declares each buffer that is only read as a texture."""

    def __init__(self, program, source, target):
        super().__init__(program, source, target)
        self.changed = _changed_names(program)
        self.records = {}

    def __call__(self, declaration, inline):
        found = _storage_element(declaration)
        if found is None:
            return None
        slot, element = found
        declared = getattr(declaration, slot)
        if getattr(declared, "name", "") in _QUEUES or _is_buffer_array(slot, declared):
            return None
        qualifiers = {str(q) for q in getattr(declaration, "qualifiers", None) or []}
        readonly = _word_type(declared)[1] or bool(qualifiers & {"const", "readonly"})
        if not readonly and declaration.name in self.changed:
            return None
        rules = _SOURCE_RULES.get(declared_layout(declaration), "std430")
        try:
            shape = self.shape(rules, element, f"buffer {declaration.name}")
        except StructuredLayoutUnsupportedError:
            return None
        if not shape.lowerable:
            return None
        texture = A.NamedType("usampler2D")
        setattr(declaration, slot, texture)
        if slot == "var_type":
            declaration.vtype = texture
        declaration.qualifiers = [
            q
            for q in getattr(declaration, "qualifiers", None) or []
            if str(q) not in ("const", "readonly", "device", "buffer")
        ]
        declaration.attributes = [
            attribute
            for attribute in getattr(declaration, "attributes", None) or []
            if str(getattr(attribute, "name", "")).lower() not in _BUFFER_ATTRIBUTES
        ]
        # The members of a block before its runtime array are another uniform, of the same texture.
        self.records[declaration.name] = {
            "buffer": block_of_tail(declaration) or declaration.name,
            "uniform": declaration.name,
            "stride": shape.stride,
        }
        return _Buffer(declaration.name, shape, True, inline)


class _TextureWords(_Words):
    """Names the words of a texture that a helper function takes as its parameter ``words``."""

    def word(self, offset):
        if self.aligned:
            return f"{_READ_WORD}(words, {self.at((self.rest + offset) // 4)})"
        return f"{_READ_WORD}(words, {self.at(offset)} >> 2u)"

    def read(self, shape, offset):
        if shape.bits != 64 or shape.kind == "f":
            return super().read(shape, offset)
        # :mod:`.wide_integers` holds a 64-bit integer in the two words themselves.
        value = f"packUint2x32(uvec2({self.word(offset)}, {self.word(offset + 4)}))"
        return f"int64_t({value})" if shape.kind == "i" else value


class _TextureRewriter(_ByteRewriter):
    """Rewrites reads of a buffer into reads of its texture. A sampler can be a parameter in GLSL, so every buffer
    shares the functions that load a value."""

    def __init__(self, program, buffers, target, parameter_plans=None):
        super().__init__(program, buffers, target, parameter_plans)
        self.lengths = {}  # the name of a buffer -> that of the uniform with its length
        self.declared_names = _declared_names(program)

    def word(self, place, base, offset=0):
        return call(_READ_WORD, [self.buffer_reference(place), base])

    def read(self, place):
        if self.whole_word(place):
            return super().read(place)
        return call(
            self.load_helper(place),
            [self.buffer_reference(place), self.place_base(place)],
        )

    def load_helper(self, place):
        if place.swizzle is None:
            kind = place.shape.key()
        else:
            kind = f"{place.shape.key()}_{'_'.join(map(str, place.swizzle))}"
        name = f"{_LOAD}{kind}{self.suffix(place)}"
        if name not in self.helpers:
            aligned = self.aligned(place)
            words = _TextureWords("words", aligned, place.offset % 4 if aligned else 0)
            self.helpers[name] = (
                f"{place.shape.type_text()} {name}(usampler2D words, uint base) "
                f"{{ return {self.value_text(place, words)}; }}"
            )
        return name

    def passed_words(self, buffer, offset):
        self.refuse(f"a pointer into {buffer.name} is passed to a function")

    def dimensions(self, buffer, arguments, selector=None):
        """The length of ``buffer``, which the host gives in a uniform beside the texture."""
        if buffer.inline:
            self.refuse(f"the length of the buffer parameter {buffer.name}")
        if buffer.name not in self.lengths:
            self.lengths[buffer.name] = _fresh_name(
                f"{buffer.name}_length", self.declared_names
            )
        count = A.IdentifierNode(self.lengths[buffer.name])
        if len(arguments) == 1:
            return count
        written = [A.AssignmentNode(arguments[1], count)]
        if len(arguments) == 3:
            stride = _literal(buffer.shape.stride)
            written.append(A.AssignmentNode(arguments[2], stride))
        return A.BlockNode(written)


def _rewrite(program, source, target):
    refusals = []
    vars(program).update(vars(lower_byte_address_buffers(program, refusals.append)))
    if refusals:
        return False
    planner = _TexturePlanner(program, source, target)
    rewriters = []

    def rewriter(*arguments):
        rewriters.append(_TextureRewriter(*arguments))
        return rewriters[0]

    if not rewrite_buffers(program, target, planner, rewriter):
        return False
    for name, length in sorted(rewriters[0].lengths.items()):
        planner.records[name]["length"] = length
        program.global_variables.append(A.VariableNode(length, A.PrimitiveType("uint")))
    program.functions[0:0] = _parse_helpers([_READ_WORD_TEXT])
    for function in program.functions:
        if str(function.name).startswith((_READ_WORD, _LOAD)):
            function.annotations[GENERATED] = True
            for node in function.walk():
                # The width of a texture is not zero, and the other operations are exact.
                if isinstance(node, A.BinaryOpNode):
                    node.annotations["cgl_rule_exempt"] = True
    program.annotations[ANNOTATION] = [
        record for _name, record in sorted(planner.records.items())
    ]
    return True


def read_buffers_from_textures(program, source, target) -> None:
    """Declare the buffers of ``program`` that it only reads as textures for WebGL. A program with an access that a
    texture cannot answer keeps its buffers, which the generator refuses."""
    if target != "webgl" or not isinstance(program, A.ShaderNode):
        return
    source = str(source or "").lower()
    for index_pointers in (False, True):
        # Indexing already works on a private copy. Keep both attempts
        # isolated until all accesses have been rewritten successfully.
        candidate = (
            indexed_struct_program(program, target, source)
            if index_pointers
            else copy.deepcopy(program)
        )
        if candidate is None:
            return
        try:
            changed = _rewrite(candidate, source, target)
        except StructuredLayoutUnsupportedError:
            continue
        if changed:
            vars(program).update(vars(candidate))
        return


def buffer_texture_records(program):
    """The buffers that ``program`` reads from textures: the uniform and the bytes of an element of each."""
    return (getattr(program, "annotations", None) or {}).get(ANNOTATION, [])


def with_buffer_texture_header(code, records, output_name):
    """GLSL ``code`` with a ``// crosstl-buffer-textures:`` header for the ``records`` it has a uniform for.
    ``output_name`` gives the name of a uniform in the output."""
    declared = []
    for record in records:
        kept = {key: record[key] for key in ("buffer", "stride")}
        for key, sort in (("uniform", "usampler2D"), ("length", "uint")):
            name = output_name(record[key]) if key in record else None
            if name and re.search(rf"\b{sort}\s+{re.escape(name)}\s*;", code):
                kept[key] = name
        if len(kept) > 2:
            declared.append(kept)
    if not declared:
        return code
    payload = {"schemaVersion": 1, "format": "R32UI", "textures": declared}
    return with_artifact_contract_header(
        code,
        BUFFER_TEXTURE_PREFIX
        + json.dumps(payload, sort_keys=True, separators=(",", ":")),
    )
