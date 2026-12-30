"""Storage buffers with 8- and 16-bit values in the source's own layout, as 32-bit words read and written at byte
offsets.

GLSL has 8- and 16-bit storage only through Vulkan extensions, so GLSL output gives every ``uchar``, ``short`` and
``half`` of a storage buffer 32 bits, and the runtime binding manifest reports that layout to the host. SPIR-V and WGSL
output do the same. HLSL has 16-bit types and no 8-bit one, so HLSL output gives a ``uchar`` 32 bits. A host that keeps
the source program's bytes has other offsets: ``struct { uchar a; uchar b; ushort c; uint d; }`` takes 8 bytes in Metal,
CUDA, HIP, OpenCL C and HLSL and 16 in the output.

``narrow_buffer_layout="source"`` asks for the source's bytes. :func:`legalize_narrow_storage` then rewrites each
buffer whose element holds such a value into a buffer of ``uint`` words, and every access into reads and writes of the
bits at the value's own offset:

.. code-block:: glsl

    o[i] = p[i].b;     o[i] = uint8(p[i * 2u] >> 8u);
    p[i].b = v;        atomicAnd(p[i * 2u], 0xFFFF00FFu); atomicOr(p[i * 2u], (uint(v) & 0xFFu) << 8u);

- A value that shares its word with others is written with ``atomicAnd`` and ``atomicOr``: two invocations may write
  neighbouring bytes at the same time, and a plain read, change and write of the word would lose one of them. A store
  of a whole struct writes each word it fills with a plain assignment. Padding is not written.
- An element whose size is not a multiple of four (``uchar``, ``struct { uchar r, g, b; }``) starts inside a word, so
  its offsets are computed in bytes. The host has to bind a whole number of words.
- The offsets follow the buffer's ``@buffer_layout``, or std430's rules without one (docs/source/adr/0005), which give
  an 8- or 16-bit scalar the alignment of its size.
- ``bool`` takes one byte in the C languages, as a ``uchar`` does, and 32 bits elsewhere.
- HLSL output keeps a buffer whose numbers have 16 bits or more, which it stores in the source's layout already, and
  Slang output keeps one that HLSL's layout rules place alike.

Some buffers have no widened form: ``packed_half3`` puts its elements three halves apart, and no target has a vector
that a widened copy could follow. A program with such a buffer is stored in the source's bytes without a request
(:func:`keep_source_bytes`), all its buffers alike, and a project's report says so in ``narrowBufferLayout``.

The pass shares the traversal of :mod:`.structured_layouts`, whose diagnostics it raises for the accesses neither can
follow.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
from dataclasses import replace

from .. import ast as A
from ..codegen.union_layout import union_size
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import buffer_value_type, iter_functions
from .rewrite import call, is_pure
from .scoped_walk import program_stages
from .structured_layouts import (
    _KINDS,
    _QUEUES,
    _READ,
    _SOURCE_RULES,
    _WRAPPERS,
    WGSL_TARGETS,
    StructuredLayoutUnsupportedError,
    _Buffer,
    _component,
    _helper_buffer,
    _is_buffer_array,
    _literal,
    _parse_helpers,
    _product,
    _Rewriter,
    _rust_slice_reads,
    _Shape,
    _Shapes,
    _substitute,
    _sum,
    _uint,
    _word_type,
    declared_layout,
    keeps_layout,
    rewrite_buffers,
)

__all__ = [
    "LAYOUTS",
    "NarrowBufferLayoutError",
    "TARGETS",
    "check_narrow_buffer_layout",
    "keep_source_bytes",
    "keeps_source_layout",
    "kept_source_bytes",
    "legalize_narrow_storage",
    "may_keep_source_bytes",
    "recording_kept_source_bytes",
    "reports_constant_layouts",
    "request_narrow_buffer_layout",
    "split_refused_elements",
]

LAYOUTS = ("widened", "source")

TARGETS = (
    frozenset({"opengl", "glsl", "directx", "hlsl", "vulkan", "spirv", "slang"})
    | WGSL_TARGETS
)
# Targets with 16-bit storage and no 8-bit type. Their buffers of 16-bit values keep the source's layout without words
# (:mod:`.padded_layouts`).
_HALFWORD_TARGETS = frozenset({"directx", "hlsl"})
# Targets that have 8- and 16-bit storage and place the members of a structure by rules of their own.
_WHOLE_STRUCTURE_TARGETS = frozenset({"mojo", "rust"})
# The program annotation that holds the requested layout.
_REQUEST = "narrow_buffer_layout"
_REPORTED = "reported_constant_layouts"
# The annotation of a program that keeps the source's layout without a request, because it has no widened one.
_KEPT = "source_byte_buffers"
_RECORDING = contextvars.ContextVar(_KEPT, default=None)
# Languages whose ``bool`` takes one byte in a buffer.
_BYTE_BOOL_SOURCES = frozenset({"metal", "cuda", "hip", "opencl", "mojo", "rust"})


class NarrowBufferLayoutError(TranslationDiagnostic):
    """A ``narrow_buffer_layout`` that does not exist, or narrow values that the target cannot write or read."""

    code = f"{CODE_PREFIX}narrow-buffer-layout-unsupported"


class _ByteShapes(_Shapes):
    """The shapes of element types whose scalars take one, two, four or eight bytes, with offsets in bytes."""

    unit = 1

    def __init__(self, program, rules, bool_bits=32):
        super().__init__(program, rules)
        self.bool_bits = bool_bits

    def value(self, type_node):
        value = buffer_value_type(type_node)
        if value is None:
            return None
        if value.kind not in _KINDS:
            return self.opaque(type_node, value.kind, value.bits, value.lanes)
        return _Shape(
            "scalar" if value.lanes == 1 else "vector",
            kind=value.kind,
            lanes=value.lanes,
            source=self.source,
            bits=self.bool_bits if value.kind == "b" else value.bits,
        )

    def matrix(self, type_node, bits, rows, columns):
        shape = super().matrix(type_node, 32, rows, columns)
        if bits not in (16, 32):
            return super().matrix(type_node, bits, rows, columns)
        return replace(shape, bits=bits)

    def row_major(self, shape):
        if shape.form == "array":
            return replace(shape, element=self.row_major(shape.element))
        if shape.form != "matrix":
            return super().row_major(shape)
        row = replace(shape, form="vector", lanes=shape.count, count=0)
        return replace(shape, step=row.stride)

    def union(self, struct, context):
        return self.opaque(struct.name, "u", 8 * union_size(struct), 1)


def _number_widths(shape):
    """The sizes in bits of the numbers in ``shape``, and 1 for a ``bool`` of one byte."""
    if shape.form == "array":
        return _number_widths(shape.element)
    if shape.form == "struct":
        return {
            width
            for _name, member, _offset in shape.members
            for width in _number_widths(member)
        }
    kind, bits = (
        shape.opaque[:2] if shape.form == "opaque" else (shape.kind, shape.bits)
    )
    if kind == "b":
        return {1} if bits == 8 else set()
    return {bits}


def _needs_words(shape, target):
    """Whether ``target`` stores a narrow value of ``shape`` in more bits than the source."""
    widths = _number_widths(shape)
    if not widths & {1, 8, 16}:
        return False
    if target == "slang":
        # Slang has every narrow number, and stores a bool in 32 bits.
        return 1 in widths or not keeps_layout(shape, target)
    return target not in _HALFWORD_TARGETS or bool(widths & {1, 8})


# -- planning ----------------------------------------------------------------------------


def _storage_element(declaration):
    """The ``(type slot, element type)`` of a storage buffer or a parameter that takes one, or ``None``."""
    slot = "param_type" if isinstance(declaration, A.ParameterNode) else "var_type"
    declared = getattr(declaration, slot, None)
    qualifiers = {str(q) for q in getattr(declaration, "qualifiers", None) or []}
    if isinstance(declared, A.PointerType):
        space = str(declared.address_space or "")
        if space == "device" or qualifiers & {"buffer", "device"}:
            return slot, declared.pointee_type
        return None
    if _is_buffer_array(slot, declared):
        return slot, declared.element_type.generic_args[0]
    if isinstance(declared, A.ArrayType):
        # ``var<storage> p: array<T>``, the parameter of a compute entry.
        storage = {
            str(q).lower()
            for q in getattr(declaration, "resource_qualifiers", None) or []
        }
        if slot == "param_type" and declared.size is None and "storage" in storage:
            return slot, declared.element_type
        return None
    if (
        isinstance(declared, A.NamedType)
        and len(declared.generic_args or []) == 1
        and (
            declared.name in _WRAPPERS | _QUEUES
            or (slot == "param_type" and declared.name == "ptr")
        )
    ):
        return slot, declared.generic_args[0]
    return None


def _declarations(program):
    """The variables outside functions and the parameters of ``program``."""
    yield from getattr(program, "global_variables", None) or []
    for stage in program_stages(program):
        yield from getattr(stage, "local_variables", None) or []
    for function in iter_functions(program):
        yield from getattr(function, "parameters", None) or []


class _Planner:
    def __init__(self, program, source, target):
        self.program, self.target = program, target
        self.bool_bits = 8 if source in _BYTE_BOOL_SOURCES else 32
        self.shapes = {}

    def shape(self, rules, element, context):
        if rules not in self.shapes:
            self.shapes[rules] = _ByteShapes(self.program, rules, self.bool_bits)
        return self.shapes[rules].of(element, context)

    def narrow_element(self, declaration):
        """The type slot and the shape of the elements of a buffer with narrow values, else ``None``."""
        found = _storage_element(declaration)
        if found is None:
            return None
        slot, element = found
        rules = _SOURCE_RULES.get(declared_layout(declaration), "std430")
        try:
            shape = self.shape(rules, element, f"buffer {declaration.name}")
        except StructuredLayoutUnsupportedError:
            # Its element has no computable layout, which the later layout passes report where it matters.
            return None
        return (slot, shape) if _needs_words(shape, self.target) else None

    def is_marked(self, declaration):
        """Whether ``declaration`` is a buffer with narrow values and a layout of its own."""
        layout = _SOURCE_RULES.get(declared_layout(declaration))
        return layout is not None and self.narrow_element(declaration) is not None

    def __call__(self, declaration, inline):
        """A :class:`_Buffer` for a buffer whose elements hold narrow values, else ``None``."""
        found = self.narrow_element(declaration)
        if found is None:
            return None
        slot, shape = found
        context = f"buffer {declaration.name}"
        declared = getattr(declaration, slot)
        name = getattr(declared, "name", "")
        if name in _QUEUES:
            raise StructuredLayoutUnsupportedError(
                f"{context}: an append or consume buffer with 8- or 16-bit members",
                target=self.target,
            )
        if not shape.lowerable:
            raise StructuredLayoutUnsupportedError(
                f"{context}: its element type holds 8- or 16-bit members, which {self.target} output stores in "
                "32-bit words, beside a matrix or another value that cannot be split into words",
                target=self.target,
            )
        qualifiers = {str(q) for q in getattr(declaration, "qualifiers", None) or []}
        if name == "ptr":
            new_type, readonly = A.NamedType("ptr", [A.PrimitiveType("uint")]), False
        else:
            new_type, readonly = _word_type(declared)
        setattr(declaration, slot, new_type)
        if slot == "var_type":
            declaration.vtype = new_type
        declaration.attributes = [
            attribute
            for attribute in getattr(declaration, "attributes", None) or []
            if str(getattr(attribute, "name", "")).lower() != "buffer_layout"
        ]
        return _Buffer(
            declaration.name,
            shape,
            readonly or "const" in qualifiers,
            inline,
            array=_is_buffer_array(slot, declared),
        )


class _RefusedElements(_Planner):
    """Plans only the buffers whose elements the target lays out differently and :mod:`.structured_layouts` cannot
    split, because a value is not 32 bits wide."""

    def __init__(self, program, source, target):
        super().__init__(program, source, target)
        self.whole = {}

    def narrow_element(self, declaration):
        found = _storage_element(declaration)
        rules = _SOURCE_RULES.get(declared_layout(declaration))
        if found is None or rules is None:
            return None
        slot, element = found
        context = f"buffer {declaration.name}"
        if rules not in self.whole:
            self.whole[rules] = _Shapes(self.program, rules)
        try:
            whole = self.whole[rules].of(element, context)
            shape = self.shape(rules, element, context)
        except StructuredLayoutUnsupportedError:
            return None
        if whole.lowerable or not shape.lowerable:
            return None
        if self.target == "rust":
            return None if _rust_slice_reads(whole) else (slot, shape)
        if self.target in TARGETS and _needs_words(shape, self.target):
            return None  # The program keeps the source's bytes in all its buffers, or in none.
        if keeps_layout(whole, self.target):
            return None
        return slot, shape


def split_refused_elements(program, source, target) -> int:
    """Store as words the buffers of ``program`` whose elements ``target`` can neither lay out as the source does nor
    split into 32-bit values; returns how many.

    Mojo aligns a three-component vector to 16 bytes and rust-gpu needs the strides of std430, so neither has a
    structure for ``struct { float3 a; float b; uchar c; }`` of CUDA. A program with an access that cannot be followed
    is left as it is, and the target's own diagnostic names the buffer.
    """
    target = str(target or "").lower()
    if target not in _WHOLE_STRUCTURE_TARGETS | TARGETS:
        return 0
    if not isinstance(program, A.ShaderNode):
        return 0
    source = str(source or "").lower()
    planner = _RefusedElements(program, source, target)
    if not any(map(planner.narrow_element, _declarations(program))):
        return 0
    changed = copy.deepcopy(program)
    planner = _RefusedElements(changed, source, target)
    try:
        count = rewrite_buffers(changed, target, planner, _ByteRewriter)
    except StructuredLayoutUnsupportedError:
        return 0
    vars(program).update(vars(changed))
    return count


# -- words of a value ----------------------------------------------------------------------


class _Words:
    """How generated text names the word and the bit of a byte offset from ``base``.

    ``aligned`` text has ``base`` count words and ``rest`` give the bytes the value starts after it; other text has
    ``base`` count bytes.
    """

    def __init__(self, buffer, aligned, rest=0, base="base"):
        self.buffer, self.aligned, self.rest, self.base = buffer, aligned, rest, base

    def word(self, offset):
        if self.aligned:
            return f"{self.buffer}[{self.at((self.rest + offset) // 4)}]"
        return f"{self.buffer}[{self.at(offset)} >> 2u]"

    def at(self, offset):
        return f"({self.base} + {offset}u)" if offset else self.base

    def shift(self, offset):
        """How far the bits at ``offset`` are from the low end of their word, or ``""`` for no distance."""
        if self.aligned:
            start = (self.rest + offset) % 4 * 8
            return f"{start}u" if start else ""
        return f"(({self.at(offset)} & 3u) * 8u)"

    def read(self, shape, offset):
        """The value of the scalar ``shape`` at ``offset``."""
        word = self.word(offset)
        if shape.bits == 64:
            high = self.word(offset + 4)
            if shape.kind == "f":
                return f"packDouble2x32(uvec2({word}, {high}))"
            bits = f"((uint64_t({high}) << 32u) | uint64_t({word}))"
            return f"int64_t({bits})" if shape.kind == "i" else bits
        if shape.bits == 32:
            if shape.kind == "b":
                return f"({word} != 0u)"
            return f"{_READ[shape.kind]}({word})" if shape.kind in _READ else word
        if shape.kind == "i":
            word = f"asint({word})"
        shift = self.shift(offset)
        bits = f"({word} >> {shift})" if shift else word
        if shape.kind == "b":
            return f"(({bits} & {(1 << shape.bits) - 1}u) != 0u)"
        if shape.kind == "f":
            return f"as_type<float16>(uint16({bits}))"
        # The conversion keeps the low bits.
        return f"{shape.type_text()}({bits})"

    def value(self, shape, offset=0):
        """The value of ``shape`` at ``offset``."""
        if shape.form == "scalar":
            return self.read(shape, offset)
        if shape.form == "vector":
            step = shape.lane_stride
            return self.lanes(shape, range(offset, offset + shape.lanes * step, step))
        if shape.form == "struct":
            members = [
                self.value(member, offset + start)
                for _name, member, start in shape.members
            ]
            return f"{shape.name}({', '.join(members)})"
        if shape.form == "matrix":
            column = shape.column
            columns = [
                self.value(column, offset + index * column.stride)
                for index in range(shape.count)
            ]
            return f"{shape.type_text()}({', '.join(columns)})"
        element = shape.element
        elements = [
            self.value(element, offset + index * element.stride)
            for index in range(shape.count)
        ]
        return f"{shape.array_text()}({', '.join(elements)})"

    def lanes(self, shape, offsets):
        lane = _component(shape)
        values = ", ".join(self.read(lane, offset) for offset in offsets)
        return f"{shape.type_text()}({values})"

    def store(self, leaves):
        """The statements that store ``leaves``, ``(byte offset, scalar shape, value text)`` triples."""
        lines, shared = [], {}
        for offset, shape, value in leaves:
            if shape.bits == 64:
                if shape.kind == "f":
                    halves = [f"unpackDouble2x32({value}).{lane}" for lane in "xy"]
                else:
                    bits = f"uint64_t({value})"
                    halves = [f"uint({bits})", f"uint({bits} >> 32u)"]
                for index, half in enumerate(halves):
                    lines.append(f"{self.word(offset + 4 * index)} = {half};")
            elif shape.bits == 32:
                bits = f"asuint({value})" if shape.kind in _READ else f"uint({value})"
                lines.append(f"{self.word(offset)} = {bits};")
            else:
                key = self.word(offset) if self.aligned else (offset,)
                shared.setdefault(key, []).append((offset, shape, value))
        for parts in shared.values():
            word = self.word(parts[0][0])
            fields, mask = [], 0
            for offset, shape, value in parts:
                field, shift = _bits(shape, value), self.shift(offset)
                fields.append(f"({field} << {shift})" if shift else field)
                if self.aligned:
                    mask |= (1 << shape.bits) - 1 << (self.rest + offset) % 4 * 8
            joined = " | ".join(fields)
            if mask == 0xFFFFFFFF:
                lines.append(f"{word} = {joined};")
                continue
            if self.aligned:
                kept = f"{~mask & 0xFFFFFFFF}u"
            else:
                width = (1 << parts[0][1].bits) - 1
                kept = f"~({width}u << {self.shift(parts[0][0])})"
            lines.append(f"atomicAnd({word}, {kept});")
            lines.append(f"atomicOr({word}, {joined});")
        return lines


def _bits(shape, value):
    """The bits of the scalar ``value`` in the low end of a word, the rest zero."""
    if shape.kind == "b":
        return f"uint({value})"
    if shape.kind == "f":
        return f"uint(as_type<uint16>({value}))"
    if shape.kind == "i":
        return f"(asuint(int({value})) & {(1 << shape.bits) - 1}u)"
    return f"(uint({value}) & {(1 << shape.bits) - 1}u)"


def _leaves(shape, offset, value):
    """The ``(byte offset, scalar shape, value text)`` of each scalar of ``value``."""
    if shape.form == "scalar":
        return [(offset, shape, value)]
    if shape.form == "struct":
        return [
            leaf
            for name, member, start in shape.members
            for leaf in _leaves(member, offset + start, f"{value}.{name}")
        ]
    if shape.form == "vector":
        element, count = _component(shape), shape.lanes
        stride = shape.lane_stride
    elif shape.form == "matrix":
        element, count = shape.column, shape.count
        stride = element.stride
    else:
        element, count = shape.element, shape.count
        stride = element.stride
    return [
        leaf
        for index in range(count)
        for leaf in _leaves(element, offset + index * stride, f"{value}[{index}]")
    ]


# -- accesses ------------------------------------------------------------------------------


class _ByteRewriter(_Rewriter):
    """Rewrites accesses into reads and writes of the bits at byte offsets."""

    checks_calls = True

    @staticmethod
    def size(shape):
        return shape.stride

    def lane_size(self, vector):
        return vector.lane_stride

    @staticmethod
    def aligned(place):
        return place.buffer.shape.stride % 4 == 0 and not any(
            size % 4 for _expression, size in place.terms
        )

    def base(self, place, rewritten_index, rewritten_terms):
        """The word a place starts in, or its byte where a dynamic index moves it by part of a word."""
        unit = 4 if self.aligned(place) else 1
        expression = _scaled(rewritten_index, place.buffer.shape.stride // unit)
        for term, (_original, size) in zip(rewritten_terms, place.terms):
            expression = _sum(expression, _scaled(term, size // unit))
        if place.offset // unit:
            expression = _sum(expression, _literal(place.offset // unit))
        return expression

    def words(self, place, buffer, base="base"):
        aligned = self.aligned(place)
        return _Words(buffer, aligned, place.offset % 4 if aligned else 0, base)

    def suffix(self, place):
        """What tells apart helpers of one value type that start at different bytes of a word, or hold other lanes."""
        shape, start = place.shape, ""
        if place.swizzle is not None and shape.lane_stride != 4:
            start = f"_{shape.bits}" + (f"_rows{shape.step}" if shape.step else "")
        if not self.aligned(place):
            return f"{start}_bytes"
        return f"{start}_{place.offset % 4}" if place.offset % 4 else start

    @staticmethod
    def whole_word(place):
        return (
            place.shape.form == "scalar"
            and place.shape.bits == 32
            and place.swizzle is None
        )

    def read(self, place):
        if self.whole_word(place):
            return super().read(place)
        base = self.place_base(place)
        # A scalar inside a known word reads that word once; other values repeat the index of their first word.
        if place.buffer.inline or (
            place.shape.form == "scalar"
            and place.shape.bits < 32
            and self.aligned(place)
            and place.selector is None
        ):
            return self.inline_read(place, base)
        return call(self.load_helper(place), self.helper_arguments(place, base))

    def write(self, place, value, value_type=None, operand=False):
        if self.whole_word(place):
            return super().write(place, value, value_type, operand)
        base = self.place_base(place)
        if place.buffer.inline:
            return self.inline_write(place, base, value)
        return call(self.store_helper(place), self.helper_arguments(place, base, value))

    def value_text(self, place, words):
        if place.swizzle is None:
            return words.value(place.shape)
        step = place.shape.lane_stride
        return words.lanes(place.shape, [lane * step for lane in place.swizzle])

    def store_text(self, place, words, value):
        if place.swizzle is None:
            return " ".join(words.store(_leaves(place.shape, 0, value)))
        lane, step = _component(place.shape), place.shape.lane_stride
        leaves = [
            (offset * step, lane, f"{value}[{index}]")
            for index, offset in enumerate(place.swizzle)
        ]
        return " ".join(words.store(leaves))

    def inline_read(self, place, base):
        single = place.shape.form == "scalar" and self.aligned(place)
        if not single and not is_pure(base):
            self.refuse(
                f"a read from the buffer parameter {place.buffer.name} at an index with side effects is not "
                "supported"
            )
        text = self.value_text(place, self.words(place, place.buffer.name))
        function = _parse_helpers(
            [f"{place.shape.type_text()} __cgl_inline(uint base) {{ return {text}; }}"]
        )[0]
        return _substitute(function.body.statements[0].value, {"base": base})

    def inline_write(self, place, base, value):
        self.check_writable(place)
        words = self.words(place, place.buffer.name, "__cgl_base")
        type_text = place.shape.type_text()
        function = _parse_helpers(
            [
                f"void __cgl_inline() {{ {{ uint __cgl_base = __cgl_base_in; {type_text} __cgl_value = "
                f"__cgl_value_in; {self.store_text(place, words, '__cgl_value')} }} }}"
            ]
        )[0]
        block = function.body.statements[0]
        return _substitute(block, {"__cgl_base_in": base, "__cgl_value_in": value})

    def check_writable(self, place):
        if place.buffer.readonly:
            self.refuse(f"{place.buffer.name} is a read-only structured buffer")

    def load_helper(self, place):
        name = self.helper_name("load", place) + self.suffix(place)
        self.owners[name] = place.buffer.stage
        if name not in self.helpers:
            buffer, selector = _helper_buffer(place.buffer)
            text = self.value_text(place, self.words(place, buffer))
            self.helpers[name] = f"{place.shape.type_text()} {name}({selector}uint base) {{ return {text}; }}"
        return name

    def store_helper(self, place):
        self.check_writable(place)
        name = self.helper_name("store", place) + self.suffix(place)
        self.owners[name] = place.buffer.stage
        if name not in self.helpers:
            buffer, selector = _helper_buffer(place.buffer)
            body = self.store_text(place, self.words(place, buffer), "value")
            self.helpers[name] = f"void {name}({selector}uint base, {place.shape.type_text()} value) {{ {body} }}"
        return name

    # The buffer as a whole --------------------------------------------------------------------

    def passed_buffer(self, name, index, argument):
        passed = super().passed_buffer(name, index, argument)
        if passed is None and any(
            index < len(plans) and plans[index]
            for plans in self.parameter_plans.get(name, [])
        ):
            self.refuse(
                f"{name} takes a buffer with 8- or 16-bit members and is called with memory that is not "
                "such a buffer"
            )
        return passed

    def atomic(self, node, name, place, arguments):
        if place.shape.bits != 32:
            self.refuse(
                f"{name} on a member of {place.buffer.name} that is not 32 bits wide"
            )
        return super().atomic(node, name, place, arguments)

    def passed_words(self, buffer, offset):
        if buffer.shape.stride % 4:
            self.refuse(
                f"a pointer into {buffer.name}, whose elements do not start at whole words, is passed to a function"
            )
        return _product(offset, _literal(buffer.shape.words))

    def element_count(self, buffer, words):
        stride = buffer.shape.stride
        if stride % 4 == 0:
            return super().element_count(buffer, words)
        return A.BinaryOpNode(_product(words, _literal(4)), "/", _literal(stride))


def _scaled(index, factor):
    return _uint(index) if factor == 1 else _product(_uint(index), _literal(factor))


def check_narrow_buffer_layout(layout, target) -> None:
    """Refuse a ``narrow_buffer_layout`` that does not exist or that ``target`` does not write."""
    if layout not in LAYOUTS:
        raise NarrowBufferLayoutError(
            f"narrow_buffer_layout must be 'widened' or 'source', got {layout!r}",
            target=target,
        )
    if layout == "source" and str(target or "").lower() not in TARGETS:
        raise NarrowBufferLayoutError(
            f"narrow_buffer_layout='source' is for targets that widen narrow values in buffers, not for {target!r}",
            target=target,
        )


def request_narrow_buffer_layout(program, layout, target, reported=False) -> None:
    """Record on ``program`` the layout its storage buffers give 8- and 16-bit values in ``target`` output.

    A project has the layout of its constant blocks ``reported`` to the host.
    """
    check_narrow_buffer_layout(layout, target)
    program.annotations[_REQUEST] = layout
    program.annotations[_REPORTED] = reported


def reports_constant_layouts(program) -> bool:
    """Whether the host fills the constant blocks of ``program`` by a report of the target's own layout."""
    return bool(program.annotations.get(_REPORTED))


def may_keep_source_bytes(program, source, target) -> bool:
    """Whether a buffer of ``program`` with a declared layout holds narrow values that ``target`` can store as words."""
    target = str(target or "").lower()
    if target not in TARGETS or keeps_source_layout(program):
        return False
    planner = _Planner(program, str(source or "").lower(), target)
    return any(map(planner.is_marked, _declarations(program)))


def keep_source_bytes(program, source, target) -> None:
    """Store every buffer of ``program`` in the source's layout, as :func:`request_narrow_buffer_layout` asks for."""
    program.annotations[_REQUEST] = "source"
    legalize_narrow_storage(program, source, target)
    program.annotations[_KEPT] = True
    recorded = _RECORDING.get()
    if recorded is not None:
        recorded.append(True)


def keeps_source_layout(program) -> bool:
    """Whether the buffers of ``program`` keep the source's layout, by request or because no other one exists."""
    return program.annotations.get(_REQUEST) == "source"


def kept_source_bytes(program) -> bool:
    """Whether the lowering of ``program`` called :func:`keep_source_bytes`."""
    return bool(program.annotations.get(_KEPT))


@contextlib.contextmanager
def recording_kept_source_bytes():
    """Within the block, the yielded list is filled when a program that is lowered keeps the source's layout."""
    recorded = []
    token = _RECORDING.set(recorded)
    try:
        yield recorded
    finally:
        _RECORDING.reset(token)


def legalize_narrow_storage(program, source, target) -> int:
    """Rewrite the buffers with 8- or 16-bit values for ``target`` where the source's layout was requested; returns
    how many."""
    target = str(target or "").lower()
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    if program.annotations.get(_REQUEST) != "source":
        return 0
    from .narrow_blocks import keep_block_bytes

    blocks = keep_block_bytes(program, target)
    planner = _Planner(program, str(source or "").lower(), target)
    return blocks + rewrite_buffers(program, target, planner, _ByteRewriter)
