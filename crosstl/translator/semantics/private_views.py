"""Local variables read and written as another type through a pointer cast, written on their own scalars.

C kernels take the bits of a value apart through its address: ``*(int*)&f``, ``((float*)&v)[1]``, ``*(Pair*)&words``.
Most targets have no pointer to a local variable, or none that changes its type. :func:`lower_private_views` writes
each access as the scalars it covers:

.. code-block:: c

    int i = *(int*)&f;            int i = asint(f);
    ((float*)&v)[1] = 2.0;        v[1] = 2.0;
    Pair p = *(Pair*)&words;      Pair p = cgl_view_load_Pair_from_ivec2(words);
    *(Pair*)&words = p;           cgl_view_store_Pair_to_ivec2(words, p);

- Types are laid out by the rules of the source language, and an access has to stay inside the variable.
- An index that is not a constant selects a word of a variable that is a vector, a matrix or an array of 32-bit
  scalars. Any other variable, such as a structure in ``((uint*)&s)[i]``, is read and written by functions that choose
  among its words.
- A pointer local (``int* p = (int*)&f;``) that is only dereferenced and never moved is the variable it points into.

Other uses, such as a cast pointer that a function receives, stay as they are for the passes and generators after this
one. So does a ``double`` read from or written as words where the target has no ``packDouble2x32``.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import NamedTuple

from .. import ast as A
from ..codegen.buffer_member_layout import member_is_packed
from .hub_types import iter_functions
from .memory_places import literal_int, pointee_type
from .memory_views import (
    _COMPONENTS,
    _FROM_UINT,
    ViewWords,
    _scalar_of,
    _ViewError,
    converted,
    lanes_of,
    layout_rules,
    packs_vectors,
    spelling,
    vector_spelling,
)
from .packed_locals import packed_type
from .rewrite import call, child_slot_list, child_values, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker
from .structured_layouts import _layout, _parse_helpers

__all__ = ["lower_private_views"]

_SHARED = frozenset(
    {"threadgroup", "workgroup", "groupshared", "shared", "static", "device", "buffer"}
)


# CUDA and HIP output cast the pointer itself, and CrossGL keeps the cast. So does Metal output for a Metal program,
# whose casts name the address space.
_NATIVE_POINTERS = frozenset({"", "cgl", "crossgl", "cuda", "hip"})
# These targets take the two words of a ``double``.
_DOUBLE_WORDS = frozenset(
    {"directx", "hlsl", "opengl", "glsl", "slang", "spirv", "vulkan"}
)


# Functions that choose among more words than this would be slower than any memory.
_MOST_WORDS = 128

# The operand of a node that names a part of another place.
_PLACE_FIELDS = (
    "array_expr",
    "object_expr",
    "vector_expr",
    "pointer_expr",
    "operand",
    "expression",
    "left",
)


class _Scalar(NamedTuple):
    kind: str
    bits: int
    offset: int
    text: str

    @property
    def end(self):
        return self.offset + self.bits // 8


class _Memory(NamedTuple):
    """The bytes of the local variable ``name`` from ``offset`` on; ``index`` is a sum of ``(factor, node)``.

    ``array`` is the array whose first element the pointer was: its expression, its type, its offset and the number of
    the terms in ``index`` that chose it.
    """

    name: str
    type: object
    offset: int
    index: tuple = ()
    array: tuple | None = None

    def moved(self, node, stride):
        value = _integer(node)
        if value is None:
            return self._replace(index=(*self.index, (stride, node)))
        return self._replace(offset=self.offset + value * stride)


class _Pointer(NamedTuple):
    memory: _Memory
    pointee: object
    cast: bool  # Whether the pointee is not the type of the memory there.


class _Layouts(ViewWords):
    """The scalars of values, and the helper functions that copy one type's bytes into another's."""

    def __init__(self, program, rules, packed, doubles):
        super().__init__(program, rules, packed)
        self.doubles = doubles
        self.names = {f.name for f in iter_functions(program)}

    def size(self, shape):
        return _layout(shape, self.rules)[0]

    def scalars(self, shape, text):
        return [
            _Scalar(kind, 8 if kind == "b" else bits, offset, value)
            for kind, bits, offset, value in self._scalars(shape, 0, text)
        ]

    def _check(self, shape):
        if not _is_double(shape):
            super()._check(shape)

    def _scalars(self, shape, offset, value):
        if _is_double(shape) and not self.doubles:
            raise _ViewError("a double")
        return super()._scalars(shape, offset, value)

    def _word_of(self, memory, offset):
        """The ``uint`` text of the four bytes at ``offset`` of the scalars ``memory``."""
        parts = []
        for scalar in memory:
            if scalar.end <= offset or scalar.offset >= offset + 4:
                continue
            if scalar.bits == 32 and scalar.offset == offset:
                return _bits_text(scalar)
            if scalar.bits == 64 and (offset - scalar.offset) % 4 == 0:
                high = offset != scalar.offset
                if scalar.kind == "f":
                    return f"unpackDouble2x32({scalar.text}).{'y' if high else 'x'}"
                wide = f"uint64({scalar.text})"
                return f"uint({wide} >> 32)" if high else f"uint({wide})"
            if scalar.offset < offset or scalar.end > offset + 4:
                raise _ViewError("a value across two words")
            shift = 8 * (scalar.offset - offset)
            text = _bits_text(scalar)
            parts.append(f"({text} << {shift}u)" if shift else text)
        return f"({' | '.join(parts)})" if parts else "0u"

    def load(self, memory_shape, shape, offset):
        """The function that reads ``shape`` at byte ``offset`` of a ``memory_shape``."""
        memory = self.scalars(memory_shape, "memory")
        exact = {(s.kind, s.bits, s.offset): s.text for s in memory}
        wanted = self.scalars(shape, "loaded")

        def value(scalar):
            start = scalar.offset + offset
            found = exact.get((scalar.kind, scalar.bits, start))
            if found is not None:
                return found
            word = start // 4 * 4
            if scalar.bits == 64:
                low, high = (self._word_of(memory, start + step) for step in (0, 4))
                if scalar.kind == "f":
                    return f"packDouble2x32(uvec2({low}, {high}))"
                joined = f"(uint64({low}) | (uint64({high}) << 32))"
                return joined if scalar.kind == "u" else f"int64({joined})"
            text = self._word_of(memory, word)
            if scalar.bits == 32:
                if start % 4:
                    raise _ViewError("a value across two words")
                return _from_bits(scalar.kind, text)
            return _narrow(scalar, text, 8 * (start - word))

        body = " ".join(f"{s.text} = {value(s)};" for s in wanted)
        name = self._name("load", shape, "from", memory_shape, offset)
        return self._declare(
            name,
            f"{_spelling(shape)} {name}({_declaration(memory_shape, 'memory')}) "
            f"{{ {_spelling(shape)} loaded; {body} return loaded; }}",
        )

    def store(self, memory_shape, shape, offset):
        """The function that writes a ``shape`` at byte ``offset`` of a ``memory_shape``."""
        written = [
            s._replace(offset=s.offset + offset) for s in self.scalars(shape, "value")
        ]
        lines = []
        for scalar in self.scalars(memory_shape, "memory"):
            covering = [
                w for w in written if w.end > scalar.offset and w.offset < scalar.end
            ]
            if not covering:
                continue
            first = covering[0]
            if first[:3] == scalar[:3]:
                lines.append(f"{scalar.text} = {first.text};")
                continue
            lines.append(f"{scalar.text} = {self._merged(scalar, covering)};")
        name = self._name("store", shape, "to", memory_shape, offset)
        return self._declare(
            name,
            f"void {name}(inout {_declaration(memory_shape, 'memory')}, {_spelling(shape)} value) "
            f"{{ {' '.join(lines)} }}",
        )

    def _merged(self, scalar, written):
        """The new value of ``scalar``, whose bytes the scalars ``written`` cover in whole or in part."""
        if scalar.bits == 64:
            words = [
                self._written_word(scalar, written, scalar.offset + step)
                for step in (0, 4)
            ]
            if scalar.kind == "f":
                return f"packDouble2x32(uvec2({words[0]}, {words[1]}))"
            joined = f"(uint64({words[0]}) | (uint64({words[1]}) << 32))"
            return joined if scalar.kind == "u" else f"int64({joined})"
        first = written[0]
        if first.offset <= scalar.offset and first.end >= scalar.end:
            word = scalar.offset // 4 * 4
            if first.bits == 64:
                word = scalar.offset
            text = self._word_of(written, word)
            if scalar.bits == 32:
                return _from_bits(scalar.kind, text)
            return _narrow(scalar, text, 8 * (scalar.offset - word))
        if any(w.offset < scalar.offset or w.end > scalar.end for w in written):
            raise _ViewError("a value across two others")
        full = (1 << scalar.bits) - 1
        mask = sum(
            ((1 << w.bits) - 1) << (8 * (w.offset - scalar.offset)) for w in written
        )
        text = self._word_of(written, scalar.offset)
        if mask != full:
            text = f"(({_bits_text(scalar)} & {full ^ mask}u) | {text})"
        if scalar.bits == 32:
            return _from_bits(scalar.kind, text)
        return _narrow(scalar, text, 0)

    def _written_word(self, scalar, written, start):
        """The ``uint`` text of the four bytes of ``scalar`` at ``start`` after the store of ``written``."""
        parts = [w for w in written if w.end > start and w.offset < start + 4]
        if not parts:
            return self._word_of([scalar], start)
        text = self._word_of(parts, start)
        if any(w.bits == 64 for w in parts):
            return text
        mask = sum(((1 << w.bits) - 1) << (8 * (w.offset - start)) for w in parts)
        if mask == 0xFFFFFFFF:
            return text
        kept = self._word_of([scalar], start)
        return f"(({kept} & {0xFFFFFFFF ^ mask}u) | {text})"

    # Accesses at an address that is not constant: functions that choose among the words of the variable.

    def _word(self, memory_shape):
        """The function that reads the word of the number ``at`` of a ``memory_shape``; the words behind it are 0."""
        memory = self.scalars(memory_shape, "memory")
        lines = [
            f"if (at == {at}u) {{ return {self._word_of(memory, 4 * at)}; }}"
            for at in self._words(memory_shape)
        ]
        name = f"cgl_view_word_of_{_key(memory_shape)}"
        return self._declare(
            name,
            f"uint {name}({_declaration(memory_shape, 'memory')}, uint at) {{ {' '.join(lines)} return 0u; }}",
        )

    def _set_word(self, memory_shape):
        """The function that writes the word of the number ``at`` of a ``memory_shape``."""
        lines = []
        memory = self.scalars(memory_shape, "memory")
        for at in self._words(memory_shape):
            word = _Scalar("u", 32, 4 * at, "value")
            held = [s for s in memory if s.offset < word.end and s.end > word.offset]
            written = [f"{s.text} = {self._merged(s, [word])};" for s in held]
            if written:
                lines.append(f"if (at == {at}u) {{ {' '.join(written)} }}")
        name = f"cgl_view_set_word_of_{_key(memory_shape)}"
        return self._declare(
            name,
            f"void {name}(inout {_declaration(memory_shape, 'memory')}, uint at, uint value) {{ {' '.join(lines)} }}",
        )

    def _words(self, memory_shape):
        count = self.size(memory_shape) // 4
        if count > _MOST_WORDS or self.size(memory_shape) % 4:
            raise _ViewError("an index into a value of many words")
        return range(count)

    def load_at(self, memory_shape, shape):
        """The function that reads ``shape`` at the byte ``at`` of a ``memory_shape``."""
        word = self._word(memory_shape)
        lines = []
        for scalar in self.scalars(shape, "loaded"):
            text, shift = _address(scalar.offset)
            if scalar.bits == 64:
                low, high = (
                    f"{word}(memory, {_address(scalar.offset + step)[0]})"
                    for step in (0, 4)
                )
                value = f"(uint64({low}) | (uint64({high}) << 32))"
                if scalar.kind == "f":
                    value = f"packDouble2x32(uvec2({low}, {high}))"
                elif scalar.kind == "i":
                    value = f"int64({value})"
            elif scalar.bits == 32:
                value = _from_bits(scalar.kind, f"{word}(memory, {text})")
            else:
                value = _narrow(scalar, f"({word}(memory, {text}) >> {shift})", 0)
            lines.append(f"{scalar.text} = {value};")
        name = self._name("load", shape, "from", memory_shape, 0) + "_at"
        return self._declare(
            name,
            f"{_spelling(shape)} {name}({_declaration(memory_shape, 'memory')}, uint at) "
            f"{{ {_spelling(shape)} loaded; {' '.join(lines)} return loaded; }}",
        )

    def store_at(self, memory_shape, shape):
        """The function that writes a ``shape`` at the byte ``at`` of a ``memory_shape``."""
        word, set_word = self._word(memory_shape), self._set_word(memory_shape)
        lines = []
        for scalar in self.scalars(shape, "value"):
            text, shift = _address(scalar.offset)
            if scalar.bits == 64:
                for step in (0, 4):
                    part = self._word_of([scalar], scalar.offset + step)
                    text = _address(scalar.offset + step)[0]
                    lines.append(f"{set_word}(memory, {text}, {part});")
                continue
            bits = _bits_text(scalar)
            if scalar.bits < 32:
                mask = f"({(1 << scalar.bits) - 1}u << {shift})"
                bits = f"(({word}(memory, {text}) & ~{mask}) | ({bits} << {shift}))"
            lines.append(f"{set_word}(memory, {text}, {bits});")
        name = self._name("store", shape, "to", memory_shape, 0) + "_at"
        return self._declare(
            name,
            f"void {name}(inout {_declaration(memory_shape, 'memory')}, uint at, {_spelling(shape)} value) "
            f"{{ {' '.join(lines)} }}",
        )

    def step(self, memory_shape, shape, offset, operator, postfix):
        """The function that adds or takes one at byte ``offset`` and returns the value before or after that."""
        if lanes_of(shape) != 1 or _scalar_of(shape)[0] == "b":
            raise _ViewError("a step of a value that is not a number")
        load = self.load(memory_shape, shape, offset)
        store = self.store(memory_shape, shape, offset)
        change = "increment" if operator == "++" else "decrement"
        order = "post" if postfix else "pre"
        name = self._name(f"{order}_{change}", shape, "in", memory_shape, offset)
        value = _spelling(shape)
        return self._declare(
            name,
            f"{value} {name}(inout {_declaration(memory_shape, 'memory')}) "
            f"{{ {value} loaded = {load}(memory); "
            f"{value} stepped = {value}(loaded {operator[0]} {value}(1)); "
            f"{store}(memory, stepped); return {'loaded' if postfix else 'stepped'}; }}",
        )

    def with_lanes(self, shape, lanes):
        """``(name, type)``: the function that gives a vector ``shape`` other ``lanes``, and the type of those."""
        whole, part = _spelling(shape), vector_spelling(shape, len(lanes))
        letters = "".join("xyzw"[lane] for lane in lanes)
        writes = "".join(
            f"    next.{'xyzw'[lane]} = part.{'xyzw'[place]};\n"
            for place, lane in enumerate(lanes)
        )
        name = f"cgl_view_with_{letters}_{whole}"
        text = f"{whole} {name}({whole} held, {part} part) {{\n    {whole} next = held;\n{writes}    return next;\n}}"
        return self._declare(name, text), part

    def _name(self, action, shape, joint, memory_shape, offset):
        at = f"_at_{offset}" if offset else ""
        return f"cgl_view_{action}_{_spelling(shape)}_{joint}_{_key(memory_shape)}{at}"

    def _declare(self, name, text):
        if name not in self.helpers:
            if name in self.names:
                raise _ViewError(f"the program declares {name}")
            self.helpers[name] = (name, text)
        return name


def _address(offset):
    """The number of the word at the byte ``at + offset``, and the bit in it, as text."""
    byte = f"(at + {offset}u)" if offset else "at"
    return f"({byte} >> 2u)", f"(({byte} & 3u) * 8u)"


def _is_double(shape):
    return shape.form == "opaque" and shape.opaque[:2] == ("f", 64)


def _spelling(shape):
    if _is_double(shape) and not shape.opaque[3]:
        return "double" if shape.opaque[2] == 1 else f"dvec{shape.opaque[2]}"
    return spelling(shape)


def _key(shape):
    if shape.form == "array":
        return f"{_key(shape.element)}_{shape.count}"
    packed = "_packed" if getattr(shape, "packed", False) else ""
    return _spelling(shape) + packed


def _declaration(shape, name):
    counts = ""
    while shape.form == "array":
        counts, shape = f"{counts}[{shape.count}]", shape.element
    return f"{_spelling(shape)} {name}{counts}"


def _bits_text(scalar):
    """The bits of ``scalar``, in the low bits of a ``uint``."""
    kind, bits, text = scalar.kind, scalar.bits, scalar.text
    if kind == "b":
        return f"uint({text})"
    if bits == 32:
        return {"f": "asuint({})", "i": "uint({})", "u": "{}"}[kind].format(text)
    if kind == "f":
        return f"(packHalf2x16(vec2(float({text}), 0.0)) & 65535u)"
    if kind == "bf":
        return f"uint(as_type<ushort>({text}))"
    return f"(uint({text}) & {(1 << bits) - 1}u)"


def _from_bits(kind, text):
    return text if kind == "u" else f"{_FROM_UINT[kind]}({text})"


def _narrow(scalar, word, shift):
    """The 8- or 16-bit ``scalar`` at bit ``shift`` of the ``uint`` text ``word``."""
    if scalar.bits + shift > 32:
        raise _ViewError("a value across two words")
    kind, bits = scalar.kind, scalar.bits
    name = f"{'u' if kind == 'u' else ''}int{bits}"
    if kind == "i":
        return f"{name}(int({word} << {32 - bits - shift}u) >> {32 - bits})"
    part = f"(({word} >> {shift}u) & {(1 << bits) - 1}u)"
    if kind == "b":
        return f"({part} != 0u)"
    if kind == "f":
        return f"float16(unpackHalf2x16({part}).x)"
    if kind == "bf":
        return f"as_type<bfloat>(uint16({part}))"
    return f"{name}({part})"


def _integer(node):
    if isinstance(node, A.UnaryOpNode) and node.operator == "-":
        value = _integer(node.operand)
        return None if value is None else -value
    return literal_int(node)


class _Views(ScopedWalker):
    def __init__(self, program, layouts):
        super().__init__(program)
        self.layouts = layouts
        self.locals = set()
        self.pointers = {}

    def run(self, function, stage):
        if function.body is None:
            # A declaration without a definition, such as a kernel that only instantiates a template.
            return
        self.locals = _private_cast_names(function)
        self.pointers = {}
        self.function = function
        if not self.locals:
            return
        self.kept = set()
        while True:
            # Only an unreplaced use needs a retry. Keep the replaced children,
            # including removed declarations, instead of copying the whole body.
            self.unwritten = {}
            self.changes = []
            self.removed = {}
            self.loop_initializers = []
            self.recheck = None
            super().run(function, stage)
            if not self.removed:
                return
            names = set(self.removed.values())
            left = {
                node.name
                for node in _nodes(function.body)
                if isinstance(node, A.IdentifierNode) and node.name in names
            }
            if not left:
                # A missing for initializer has no child slot to restore
                # on a retry. Drop it only once all uses have a form.
                for loop in self.loop_initializers:
                    loop.init = None
                return
            # An access through these pointers has no form on the variable, so none of theirs is rewritten.
            self.kept |= left
            self.pointers = {}
            # Restore nested edits before their parents, including a step
            # that first became an assignment and then a helper call.
            for owner, field, key, original in reversed(self.changes):
                set_child(owner, field, key, original)

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        if self.recheck is not None and isinstance(node, A.IdentifierNode):
            # A later declaration can hide this use or a name introduced
            # by a replacement. Check such names in the current body.
            self.recheck.add(node.name)
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
            outer = self.pointers
            self.pointers = outer.copy()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if _is_step(child) and _is_statement(node, field):
                step = self._step_statement(child)
                if step is not child:
                    self.changes.append((node, field, key, child))
                    set_child(node, field, key, step)
                    child = step
            # An assignment that has no form keeps its target: a value read there cannot be assigned to.
            assigned = isinstance(node, A.AssignmentNode) and field == "target"
            replacement = None if assigned else self._lowered(child)
            if replacement is not None:
                replacement.source_location = getattr(child, "source_location", None)
                self.changes.append((node, field, key, child))
                set_child(node, field, key, replacement)
                child = replacement
            self._walk(child)
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
            # Every declaration hides an older binding, even a declaration
            # whose initializer is not a view of a local variable.
            self.pointers.pop(node.name, None)
            self._note_pointer(node)
        if isinstance(node, A.BlockNode) and self.removed:
            kept = [s for s in node.statements if id(s) not in self.removed]
            if len(kept) != len(node.statements):
                self.changes.append((node, "statements", None, node.statements))
                node.statements = kept
        elif isinstance(node, A.ForNode) and id(node.init) in self.removed:
            self.loop_initializers.append(node)
        if scoped:
            self.pointers = outer
            self.scope.pop()

    # Pointers -----------------------------------------------------------------------------------------------------

    def _note_pointer(self, node):
        """Remember the pointer local ``node`` when every use of it can be written on the variable it points into."""
        pointee = pointee_type(node, "var_type")
        if pointee is None or node.initial_value is None:
            return
        try:
            pointer = self._pointer(node.initial_value)
        except _ViewError:
            return
        if (
            pointer is None
            or node.name in self.kept
            or not pointer.cast
            or pointer.memory.index
        ):
            return
        if self.recheck is None:
            # Most functions never reach this point. For the rest, read
            # the untouched uses of all their pointer locals together.
            self.recheck = set(_pointer_values(self.function.body))
            if node.name in self.recheck:
                return
        elif node.name in self.recheck and not _only_dereferenced(
            self.function, node.name
        ):
            return
        # A different block may declare the same name. Only this
        # declaration can be dropped with the accesses that we replaced.
        self.removed[id(node)] = node.name
        self.pointers[node.name] = pointer._replace(pointee=pointee)

    def _pointer(self, node):
        """The :class:`_Pointer` that the pointer expression ``node`` is, or ``None``."""
        if isinstance(node, A.PointerReinterpretNode):
            source = self._pointer(node.expression)
            pointee = getattr(node.target_type, "pointee_type", None)
            if source is None or pointee is None:
                return None
            return _Pointer(source.memory, pointee, True)
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            place = self._place(node.operand)
            return place and _Pointer(*place)
        if isinstance(node, A.IdentifierNode) and node.name in self.pointers:
            return self.pointers[node.name]
        if isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            pointer = self._pointer(node.left)
            if pointer is None:
                return None
            index = node.right
            if node.operator == "-":
                index = A.UnaryOpNode("-", index)
            return pointer._replace(
                memory=pointer.memory.moved(
                    index, self._stride(pointer.pointee, pointer.cast)
                )
            )
        place = self._place(node)
        if place is not None and isinstance(place[1], A.ArrayType):
            memory, declared, cast = place
            if not cast:
                array = (node, declared, memory.offset, len(memory.index))
                memory = memory._replace(array=array)
            return _Pointer(memory, declared.element_type, cast)
        return None

    def _whole(self, declared):
        """The shape of a value, whose words are the same whether a vector of three is packed or not."""
        return self.layouts.shape(declared, stepped=False)

    def _stride(self, value_type, cast=True):
        """The bytes from one ``value_type`` to the next: the type that a pointer has, or an array's when not ``cast``."""
        return self.layouts.stride(self.layouts.shape(value_type, stepped=cast))

    def _place(self, node):
        """``(memory, type, cast)`` of the part of a local variable that the lvalue ``node`` names, or ``None``."""
        if isinstance(node, A.IdentifierNode):
            declared = self.scope.node_type(node)
            if node.name not in self.locals or declared is None:
                return None
            if isinstance(declared, A.ReferenceType) or pointee_type(
                SimpleNamespace(type=declared), "type"
            ):
                return None
            return _Memory(node.name, declared, 0), declared, False
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            pointer = self._pointer(node.operand)
            return pointer and tuple(pointer)
        if isinstance(node, A.PointerAccessNode):
            pointer = self._pointer(node.pointer_expr)
            return pointer and self._member(*pointer, node.member)
        if isinstance(node, A.MemberAccessNode):
            place = self._place(node.object_expr)
            return place and self._member(*place, node.member)
        if isinstance(node, A.SwizzleNode):
            place = self._place(node.vector_expr)
            return place and self._member(*place, node.components)
        if isinstance(node, A.ArrayAccessNode):
            pointer = self._pointer(node.array_expr)
            if pointer is not None:
                stride = self._stride(pointer.pointee, pointer.cast)
                return (
                    pointer.memory.moved(node.index_expr, stride),
                    pointer.pointee,
                    pointer.cast,
                )
            place = self._place(node.array_expr)
            if place is None:
                return None
            memory, value_type, cast = place
            part, stride, _count = self.layouts._parts(self._whole(value_type))
            return memory.moved(node.index_expr, stride), _type(part), cast
        return None

    def _member(self, memory, value_type, cast, member):
        shape = self._whole(value_type)
        if shape.form == "struct":
            for (name, _part, offset), declared in zip(
                self.layouts.members(shape), self._member_types(shape.name)
            ):
                if name == member:
                    return (
                        memory._replace(offset=memory.offset + offset),
                        declared,
                        cast,
                    )
            return None
        if len(member) != 1 or member not in _COMPONENTS:
            return None
        part, stride, count = self.layouts._parts(shape)
        lane = _COMPONENTS[member]
        if lane >= count:
            return None
        return memory._replace(offset=memory.offset + lane * stride), _type(part), cast

    def _member_types(self, name):
        return [
            packed_type(m.member_type) if member_is_packed(m) else m.member_type
            for m in self.layouts.shapes.structs[name].members
        ]

    # Accesses -----------------------------------------------------------------------------------------------------

    def _lowered(self, node):
        """What to write for ``node``, or ``None`` to keep it."""
        if id(node) in self.unwritten:
            return None
        try:
            if isinstance(node, A.AssignmentNode):
                return self._stored(node)
            if _is_step(node):
                return self._stepped(node)
            place = self._cast_place(node)
            return None if place is None else self._loaded(*place)
        except _ViewError:
            if isinstance(node, A.AssignmentNode):
                self._keep_place(node.target)
            elif _is_step(node):
                self._keep_place(node.operand)
            return None

    def _keep_place(self, node):
        """Keep the lvalue ``node``, whose write has no form here: a load of it is not a place to write to."""
        while node is not None:
            self.unwritten[id(node)] = node
            node = next(
                (getattr(node, f) for f in _PLACE_FIELDS if hasattr(node, f)), None
            )

    def _step_statement(self, node):
        """``place += 1;`` for the statement ``place++;`` when the place is a view."""
        try:
            place = self._cast_place(node.operand)
        except _ViewError:
            place = None
        if place is None:
            return node
        step = A.AssignmentNode(node.operand, _int(1), f"{node.operator[0]}=")
        step.source_location = getattr(node, "source_location", None)
        return step

    def _stepped(self, node):
        place = self._cast_place(node.operand)
        if place is None:
            return None
        memory, value_type = place
        shape = self._whole(value_type)
        whole = self._check(memory, shape)
        name = self.layouts.step(
            whole, shape, memory.offset, node.operator, bool(node.is_postfix)
        )
        return call(name, [A.IdentifierNode(memory.name)])

    def _cast_place(self, node):
        if not isinstance(
            node,
            (
                A.UnaryOpNode,
                A.PointerAccessNode,
                A.MemberAccessNode,
                A.ArrayAccessNode,
                A.SwizzleNode,
            ),
        ):
            return None
        place = self._place(node)
        if place is None or not place[2]:
            return None
        return place[:2]

    def _scalar_at(self, memory, shape):
        """The scalar of the variable at ``memory`` as ``(kind, expression)`` when it has the size of ``shape``."""
        if memory.index and lanes_of(shape) == 1:
            return self._element_at(memory, shape)
        if shape.form != "scalar" or shape.kind not in "fiu":
            return None
        whole = self._whole(memory.type)
        for scalar in self.layouts.scalars(whole, memory.name):
            if scalar.offset == memory.offset and scalar.bits == 32:
                return scalar.kind, _expression(scalar.text)
        return None

    def _sole_member(self, shape):
        """``(name, shape)`` of the only member of a structure, such as the lanes of Metal's ``vec<float, 16>``."""
        if shape.form != "struct":
            return None
        members = list(self.layouts.members(shape))
        if len(members) != 1 or self.layouts.size(members[0][1]) != self.layouts.size(
            shape
        ):
            return None
        return members[0][:2]

    def _element_at(self, memory, wanted):
        """The scalar of a vector, a matrix, or an array of scalars or vectors that an index not constant selects.

        A structure that only wraps such an array counts as the array.
        """
        place, declared, start, chosen = (
            A.IdentifierNode(memory.name),
            memory.type,
            0,
            0,
        )
        if memory.array is not None:
            place, declared, start, chosen = memory.array
        place = copy.deepcopy(place)
        whole = self._whole(declared)
        while (sole := self._sole_member(whole)) is not None:
            place, whole = A.MemberAccessNode(place, sole[0]), sole[1]
        element = whole
        if whole.form == "array" or not lanes_of(whole) and whole.form != "struct":
            element = self.layouts._parts(whole)[0]
        wrapped = self._sole_member(element)
        if wrapped is not None and wrapped[1].form == "array":
            element = wrapped[1].element
            if lanes_of(element) != 1:
                raise _ViewError("an index into arrays of vectors")
        if not lanes_of(element):
            raise _ViewError("an index into a value of several types")
        kind, bits = held = _scalar_of(element)
        asked = _scalar_of(wanted)
        if kind == "b" or held != asked and not bits == asked[1] == 32:
            raise _ViewError("an index into a value of another width")
        size, offset, terms = bits // 8, memory.offset - start, memory.index[chosen:]
        if offset % size or any(factor % size for factor, _node in terms):
            raise _ViewError("an index of a part of a word")
        lanes = 1
        if element is not whole and (wrapped or lanes_of(element) > 1):
            lanes = self.layouts._parts(whole)[1] // size

        def lane_of(row, lane):
            value = A.ArrayAccessNode(place, row)
            if wrapped:
                value = A.MemberAccessNode(value, wrapped[0])
            return A.ArrayAccessNode(value, lane)

        outer = [(f, n) for f, n in terms if f // size % lanes == 0]
        inner = [(f, n) for f, n in terms if f // size % lanes]
        if lanes == 1:
            return kind, A.ArrayAccessNode(place, _sum(outer, size, offset))
        if not inner:
            lane = _int(offset // size % lanes)
            return kind, lane_of(_sum(outer, size * lanes, offset), lane)
        if not all(is_pure(node) for _factor, node in inner):
            raise _ViewError("an index with an effect")
        count = _sum(inner, size, offset)
        row = A.BinaryOpNode(copy.deepcopy(count), "/", _int(lanes))
        if outer:
            row = A.BinaryOpNode(_sum(outer, size * lanes, 0), "+", row)
        return kind, lane_of(row, A.BinaryOpNode(count, "%", _int(lanes)))

    def _check(self, memory, shape):
        whole = self._whole(memory.type)
        if memory.index:
            raise _ViewError("an index that is not constant")
        if memory.offset < 0 or memory.offset + self.layouts.size(
            shape
        ) > self.layouts.size(whole):
            raise _ViewError("an access outside the variable")
        if shape.form == "array":
            raise _ViewError("an array value")
        return whole

    def _indexed(self, memory):
        """The byte that the indices of ``memory`` lead to, for a variable of which a function has to choose the word."""
        whole = self._whole(memory.type)
        self.layouts._words(whole)
        return whole, call("uint", [_sum(memory.index, 1, memory.offset)])

    def _found_scalar(self, memory, shape):
        """:meth:`_scalar_at`, or ``None`` where an index leads into a variable without elements of one size."""
        try:
            return self._scalar_at(memory, shape)
        except _ViewError:
            self._indexed(memory)
            if shape.form == "array":
                raise
            return None

    def _loaded(self, memory, value_type):
        shape = self._whole(value_type)
        found = self._found_scalar(memory, shape)
        if found is not None:
            return converted(_scalar_of(shape)[0], *found)
        if memory.index:
            whole, at = self._indexed(memory)
            name = self.layouts.load_at(whole, shape)
            return call(name, [A.IdentifierNode(memory.name), at])
        whole = self._check(memory, shape)
        name = self.layouts.load(whole, shape, memory.offset)
        return call(name, [A.IdentifierNode(memory.name)])

    def _stored_lanes(self, node):
        """The write of several components, ``((T4*)&v)->xz = value``, as a write of the whole vector, or ``None``."""
        target = node.target
        if isinstance(target, A.SwizzleNode):
            lanes, vector = target.components, target.vector_expr
        elif isinstance(target, A.MemberAccessNode):
            lanes, vector = target.member, target.object_expr
        else:
            return None
        if len(lanes) < 2 or set(lanes) - set(_COMPONENTS):
            return None
        place = self._cast_place(vector)
        if place is None:
            return None
        memory, value_type = place
        shape = self._whole(value_type)
        numbers = [_COMPONENTS[lane] for lane in lanes]
        if max(numbers) >= (lanes_of(shape) or 0) or len(set(numbers)) < len(numbers):
            raise _ViewError("a write of these components")
        if not all(is_pure(index) for _factor, index in memory.index):
            raise _ViewError("an index with an effect")
        name, part = self.layouts.with_lanes(shape, numbers)
        value = node.value
        if node.operator != "=":
            held = A.MemberAccessNode(self._loaded(memory, value_type), lanes)
            value = A.BinaryOpNode(held, node.operator[:-1], value)
        whole = call(name, [self._loaded(memory, value_type), call(part, [value])])
        return self._stored(A.AssignmentNode(vector, whole))

    def _stored(self, node):
        place = self._cast_place(node.target)
        if place is None:
            return self._stored_lanes(node)
        memory, value_type = place
        shape, value = self._whole(value_type), node.value
        if node.operator != "=":
            if not all(is_pure(index) for _factor, index in memory.index):
                raise _ViewError("an index with an effect")
            value = A.BinaryOpNode(
                self._loaded(memory, value_type), node.operator[:-1], value
            )
        if shape.form == "scalar":
            value_kind = self.scope.infer(node.value)
            if (
                isinstance(node.value, A.LiteralNode)
                or value_kind is None
                or (
                    value_kind.kind,
                    value_kind.bits,
                    value_kind.lanes,
                )
                != (shape.kind, 32, 1)
            ):
                value = call(_spelling(shape), [value])
        found = self._found_scalar(copy.deepcopy(memory), shape)
        if found is not None:
            kind, target = found
            held = _scalar_of(shape)[0]
            return A.AssignmentNode(target, converted(kind, held, value))
        if memory.index:
            whole, at = self._indexed(memory)
            name = self.layouts.store_at(whole, shape)
            return call(name, [A.IdentifierNode(memory.name), at, value])
        whole = self._check(memory, shape)
        name = self.layouts.store(whole, shape, memory.offset)
        return call(name, [A.IdentifierNode(memory.name), value])


def _is_step(node):
    return isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--")


def _is_statement(parent, field):
    """Whether nothing reads the value of the expression in ``field`` of ``parent``."""
    return (
        isinstance(parent, (A.BlockNode, A.ExpressionStatementNode))
        or isinstance(parent, A.ForNode)
        and field == "update"
    )


def _int(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _sum(terms, size, offset):
    """The index of the elements of ``size`` bytes that ``terms`` and the constant ``offset`` add up to."""
    parts = [_scaled(node, factor // size) for factor, node in terms]
    if offset // size or not parts:
        parts.append(_int(offset // size))
    index = parts[0]
    for part in parts[1:]:
        index = A.BinaryOpNode(index, "+", part)
    return index


def _scaled(node, factor):
    node = call("int", [node])
    return node if factor == 1 else A.BinaryOpNode(node, "*", _int(factor))


def _expression(text):
    [function] = _parse_helpers([f"void cgl_view() {{ cgl_view_place = {text}; }}"])
    statement = function.body.statements[0]
    return getattr(statement, "expression", statement).value


def _type(shape):
    [function] = _parse_helpers([f"{_spelling(shape)} cgl_view() {{ }}"])
    return function.return_type


def _nodes(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(child_values(node))


def _has_casts(function):
    return function.body is not None and any(
        isinstance(n, A.PointerReinterpretNode) for n in _nodes(function.body)
    )


def _private_cast_names(function):
    """Unshadowed private names, or none when no cast can refer to private storage."""
    names, sources = {}, []
    for parameter in function.parameters or []:
        private = not _SHARED & {str(q) for q in parameter.qualifiers or []}
        names.setdefault(parameter.name, []).append(
            private and not getattr(parameter, "attributes", None)
        )
    for node in _nodes(function.body):
        if isinstance(node, A.PointerReinterpretNode):
            sources.append(node.expression)
        if isinstance(node, A.VariableNode):
            names.setdefault(node.name, []).append(
                not _SHARED & {str(q) for q in node.qualifiers or []}
            )
    locals_ = {name for name, flags in names.items() if flags == [True]}
    # _place only accepts a direct identifier in locals_. A pointer alias
    # needs a private cast before it can be used by another cast. Keep all
    # compound addresses for _place to resolve in their actual scopes.
    if any(
        not isinstance(source, A.IdentifierNode) or source.name in locals_
        for source in sources
    ):
        return locals_
    return set()


def _pointer_values(node, dereferenced=False):
    """Names used as values, outside a dereference or an offset under one."""
    if isinstance(node, A.IdentifierNode):
        if not dereferenced:
            yield node.name
        return
    indirect = (
        (isinstance(node, A.UnaryOpNode) and node.operator == "*")
        or isinstance(node, A.PointerAccessNode)
        or (
            dereferenced
            and isinstance(node, A.BinaryOpNode)
            and node.operator in ("+", "-")
        )
    )
    for child in child_values(node):
        indexed = isinstance(node, A.ArrayAccessNode) and child is node.array_expr
        yield from _pointer_values(child, indirect or indexed)


def _only_dereferenced(function, name):
    """Whether every use of the pointer local ``name`` reads or writes what it points at."""
    return name not in _pointer_values(function.body)


def lower_private_views(program, target, source="") -> None:
    """Write the accesses to local variables through pointers of another type in ``program`` on their own scalars."""
    target = str(target or "").lower()
    if target in _NATIVE_POINTERS or target == str(source or "").lower() == "metal":
        return
    if not any(_has_casts(f) for f in iter_functions(program) if f.body is not None):
        return
    layouts = _Layouts(
        program,
        layout_rules(source),
        packs_vectors(source),
        target in _DOUBLE_WORDS,
    )
    _Views(program, layouts).run_program()
    helpers = [_parse_helpers([text])[0] for _name, text in layouts.helpers.values()]
    program.functions = [*helpers, *(program.functions or [])]
