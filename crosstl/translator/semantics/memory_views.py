"""Loads and stores through pointers whose element type is not the buffer's, on the 32-bit words of the buffer.

``((ushort*)words)[i]`` reads the 16 bits at byte ``2 * i`` of a buffer of ``uint``, and ``(float*)(bytes + n)`` a
``float`` at byte ``n`` of a buffer of ``char``. Slang, WGSL and SPIR-V's logical addressing have no such pointer.
:mod:`.memory_pointers` gives a reinterpreted pointer a place of its own, a *view*: the byte it starts at, the index
of the element and the path inside it. This module writes the accesses:

- a 32-bit scalar is a word: ``asfloat(words[k])`` reads it and ``words[k] = asuint(v)`` writes it;
- any other type is read and written by a generated helper function, which takes the byte address. An 8- or 16-bit
  value is a shift of its word. Other invocations may write the rest of that word at the same time, as C lets them,
  so a store clears and sets its own bits with ``atomicAnd`` and ``atomicOr``.

A buffer whose elements are not 32-bit scalars becomes a buffer of ``uint``, which binds the same memory, and its own
elements are then read as a view too. One of 8- or 16-bit scalars keeps them while every view reads the same scalars, as
``(half4*)halves`` does (:func:`own_elements`): the host then fills it as it would without the view. Types are laid out
by the rules of the source language. As in C, an address must be a multiple of the type's alignment.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import NamedTuple

from .. import ast as A
from ..codegen.union_layout import (
    WORD_STORAGE_SIZES,
    union_alignment,
    union_size,
    union_storage_field,
)
from .bfloat16 import bfloat16_type
from .half_matrices import matrix_shape
from .hub_types import type_from_node
from .memory_places import INDEX, MEMBER, VIEW, Buffer, Scaled, literal_int
from .narrow import narrow_of
from .rewrite import call
from .structured_layouts import (
    StructuredLayoutUnsupportedError,
    _layout,
    _parse_helpers,
    _round,
    _Shape,
    _Shapes,
)

__all__ = [
    "_ViewError",
    "ViewLeaf",
    "ViewWords",
    "_NeedsView",
    "_WordsNeeded",
    "converted",
    "declare_block_words",
    "declare_wide",
    "declare_words",
    "layout_rules",
    "own_elements",
    "packs_vectors",
    "spelling",
    "lanes_of",
    "vector_spelling",
    "word_kind",
]

_COMPONENTS = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}
_SCALARS = {
    ("f", 32): "float",
    ("i", 32): "int",
    ("u", 32): "uint",
    ("b", 1): "bool",
    ("i", 8): "int8",
    ("u", 8): "uint8",
    ("i", 16): "int16",
    ("u", 16): "uint16",
    ("f", 16): "float16",
    ("bf", 16): "bfloat16",
    ("i", 64): "int64",
    ("u", 64): "uint64",
}
_VECTORS = {
    ("f", 32): "vec",
    ("i", 32): "ivec",
    ("u", 32): "uvec",
    ("b", 1): "bvec",
    ("i", 8): "i8vec",
    ("u", 8): "u8vec",
    ("i", 16): "i16vec",
    ("u", 16): "u16vec",
    ("f", 16): "f16vec",
    ("bf", 16): "bfloat16vec",
    ("i", 64): "i64vec",
    ("u", 64): "u64vec",
}
_TO_WORD = {"f": "asuint", "i": "uint", "u": "uint"}
_FROM_UINT = {"f": "asfloat", "i": "int", "u": "uint"}
_KIND_NAMES = {"f": "float", "i": "int", "u": "uint"}
# What each atomic that ``uint`` words have no operation for writes, from the bits ``old`` it read.
_FLOAT_ATOMICS = {
    "atomicAdd": "asfloat(old) + value",
    "atomicSub": "asfloat(old) - value",
    "atomicMin": "min(asfloat(old), value)",
    "atomicMax": "max(asfloat(old), value)",
}
_SIGNED_ATOMICS = {
    "atomicMin": "min(int(old), value)",
    "atomicMax": "max(int(old), value)",
}

# The atomics that do the same with the bits of signed and unsigned numbers.
SIGNLESS_ATOMICS = frozenset(
    {
        "atomicAdd",
        "atomicSub",
        "atomicAnd",
        "atomicOr",
        "atomicXor",
        "atomicExchange",
        "atomicCompSwap",
        "atomicLoad",
        "atomicStore",
    }
)
_BIT_ATOMICS = frozenset({"atomicExchange", "atomicLoad", "atomicStore"})

_SIGN_CASTS = {"i": ("uint", "int"), "u": ("int", "uint")}
# The arguments of the atomics after the place, where they are not one value.
_ATOMIC_PARAMETERS = {
    "atomicLoad": (),
    "atomicCompSwap": ("expected", "value"),
    "atomicCompareExchangeWeak": ("expected", "value"),
}


class _ViewError(Exception):
    """A view whose type or use has no form on words."""


def atomic_argument_count(operation):
    """How many arguments the atomic ``operation`` takes after the place."""
    return len(_ATOMIC_PARAMETERS.get(operation, ("value",)))


def _atomic_signature(operation, text):
    """The result and the parameters of a function for the atomic ``operation`` on a ``text``."""
    result = {"atomicStore": "void", "atomicCompareExchangeWeak": "bool"}.get(
        operation, text
    )
    changed = "inout " if operation == "atomicCompareExchangeWeak" else ""
    return result, [
        f"{changed if name == 'expected' else ''}{text} {name}"
        for name in _ATOMIC_PARAMETERS.get(operation, ("value",))
    ]


class _NeedsView(Exception):
    """A pointer to another type reaches the memory ``key``, whose accesses all have to be views."""

    def __init__(self, key):
        super().__init__(key)
        self.key = key


class _WordsNeeded(Exception):
    """The memory ``root`` has to be declared as ``uint``: a store writes part of a word."""

    def __init__(self, root):
        super().__init__(root)
        self.root = root


class ViewLeaf(NamedTuple):
    """What an lvalue in a view designates: ``shape`` at ``terms``, a sum of ``(factor, term)`` pairs and ``offset``.

    ``swizzle`` selects several components of a vector.
    """

    shape: _Shape
    terms: tuple
    offset: int
    swizzle: str = ""


def packs_vectors(source):
    """Whether ``source`` has packed vectors, which CrossGL's pointer types do not tell from the others."""
    return str(source or "").lower() == "metal"


def layout_rules(source):
    """The name in :mod:`.structured_layouts` of the rules that lay out ``source``'s types in memory."""
    source = str(source or "").lower()
    if source in ("cuda", "hip"):
        return "cuda"
    return "hlsl" if source in ("hlsl", "directx", "slang") else "metal"


def _scalar_of(shape):
    """``(kind, bits)`` of a scalar, vector or matrix shape."""
    if shape.form == "opaque":
        return shape.opaque[:2]
    return shape.kind, 1 if shape.kind == "b" else 32


def lanes_of(shape):
    """The lanes of a scalar or vector shape, or ``None`` for another."""
    if shape.form in ("scalar", "vector"):
        return shape.lanes
    if shape.form == "opaque" and not shape.opaque[3]:
        return shape.opaque[2]
    return None


def spelling(shape):
    lanes, scalar = lanes_of(shape), (
        _scalar_of(shape) if shape.form not in ("struct", "union") else None
    )
    if shape.form == "struct" or (shape.form == "union" and shape.kind):
        return shape.name
    if shape.form == "array" and shape.count:
        return f"{spelling(shape.element)}[{shape.count}]"
    if shape.form == "matrix":
        return shape.type_text()
    if shape.form == "opaque" and shape.opaque[3] and scalar == ("f", 16):
        rows, columns = shape.opaque[2:]
        return f"f16mat{columns}" + (f"x{rows}" if rows != columns else "")
    if lanes is None or scalar not in _SCALARS:
        raise _ViewError(f"{shape.form} {shape.name}")
    return _SCALARS[scalar] if lanes == 1 else f"{_VECTORS[scalar]}{lanes}"


def holds_union(shape):
    """Whether a value of ``shape`` has a union in it."""
    if shape.form == "array":
        return holds_union(shape.element)
    return shape.form == "union" or any(
        holds_union(member) for _name, member, _offset in shape.members
    )


def _union_words(shape):
    """The shape of the words that a target without unions stores the union ``shape`` as."""
    if not shape.kind:
        raise _ViewError(f"union {shape.name}")
    form = "vector" if shape.lanes > 1 else "scalar"
    return _Shape(form, "u", max(shape.lanes, 1), source=shape.source)


def vector_spelling(shape, lanes):
    """The vector type of ``lanes`` components of the vector ``shape``."""
    return f"{_VECTORS[_scalar_of(shape)]}{lanes}"


class _ViewShapes(_Shapes):
    """The shapes of element types, with binary16 matrices as columns of binary16 vectors and all members of unions."""

    # Whether the target stores a union as 32-bit words, where a value of one can be loaded and stored whole.
    union_words = False

    def of(self, type_node, context):
        brain = bfloat16_type(type_node)
        if brain is not None:
            return self.opaque(type_node, "bf", 16, brain.lanes)
        narrow = narrow_of(type_node)
        if narrow is not None and narrow.lanes > 1:
            return self.opaque(type_node, narrow.kind, narrow.bits, narrow.lanes)
        half = matrix_shape(type_node)
        if half is None:
            return super().of(type_node, context)
        columns, rows = half
        return self.opaque(type_node, "f", 16, rows, columns)

    def union(self, struct, context):
        members = tuple(
            (member.name, self.of(member.member_type, context), 0)
            for member in struct.members
        )
        size = union_size(struct)
        return _Shape(
            "union",
            kind=(
                union_storage_field(struct)
                if self.union_words and size in WORD_STORAGE_SIZES
                else ""
            ),
            lanes=size // 4,
            count=size if size % 4 else 0,
            name=struct.name,
            members=members,
            source=self.source,
            alignment=union_alignment(struct),
        )


class ViewWords:
    """The word accesses of one lowered program."""

    def __init__(self, program, rules, packed=False, blocks=(), union_words=False):
        self.rules, self.packed = rules, packed
        self.blocks = blocks  # The constant blocks declared as ``uvec4`` words.
        self.shapes = _ViewShapes(program, "metal" if rules == "cuda" else rules)
        self.shapes.union_words = union_words
        self.helpers = {}  # (root, "load" or "store", type) -> (name, text).
        self.names = set()
        self.owners = {}  # The name of several memories -> one of them.

    # Layout -------------------------------------------------------------------------------------------------------

    def shape(self, value_type, stepped=True):
        """The shape of ``value_type``, the type that a pointer has. ``stepped`` says that its elements are counted."""
        if getattr(value_type, "name", None) == "void":
            value_type = A.PrimitiveType("uint8")  # Only bytes are counted in it.
        scalar = type_from_node(value_type) or narrow_of(value_type)
        if stepped and self.packed and scalar is not None and scalar.lanes == 3:
            # ``float3*`` steps by 16 bytes and ``packed_float3*`` by 12.
            raise _ViewError("a pointer to vectors that may be packed")
        try:
            shape = self.shapes.of(value_type, "a pointer view")
        except (StructuredLayoutUnsupportedError, AttributeError) as error:
            raise _ViewError(str(error)) from error
        self._check(shape)
        return shape

    def _check(self, shape):
        """Refuse the types this module has no words for."""
        if shape.form == "array":
            self._check(shape.element)
        elif shape.form in ("struct", "union"):
            for _name, member, _offset in shape.members:
                self._check(member)
        else:
            if self.rules == "cuda" and shape.form == "matrix":
                raise _ViewError("matrix")
            spelling(shape)

    def stride(self, shape):
        size, alignment, _leaves = _layout(shape, self.rules)
        return _round(size, alignment)

    def alignment(self, shape):
        return _layout(shape, self.rules)[1]

    def repeats(self, shape, element):
        """Whether the vector ``shape`` is laid out as its lanes would be in an array of the scalar ``element``."""
        lanes = lanes_of(shape)
        return (
            lanes_of(element) == 1
            and _scalar_of(element) == _scalar_of(shape)
            and self.stride(shape) == lanes * self.stride(element)
        )

    def members(self, shape):
        """``(name, shape, byte offset)`` of the members of a struct or union shape."""
        if shape.form == "union":
            yield from shape.members
            return
        offset = 0
        for name, member, _word in shape.members:
            size, alignment, _leaves = _layout(member, self.rules)
            offset = _round(offset, alignment)
            yield name, member, offset
            offset += size

    def _parts(self, shape):
        """``(shape, byte offset)`` of the elements of an array, the columns of a matrix or the lanes of a vector."""
        if shape.form == "array":
            return shape.element, self.stride(shape.element), shape.count
        if shape.form == "matrix":
            column = _Shape("vector", shape.kind, shape.lanes, source=shape.source)
            return column, self.stride(column), shape.count
        if shape.form == "opaque" and shape.opaque[3]:
            kind, bits, rows, columns = shape.opaque
            column = replace(shape, opaque=(kind, bits, rows, 0))
            return column, self.stride(column), columns
        lanes = lanes_of(shape)
        if lanes is None or lanes == 1:
            raise _ViewError("an index of a scalar")
        if shape.form == "opaque":
            kind, bits, _rows, _columns = shape.opaque
            lane = replace(shape, opaque=(kind, bits, 1, 0))
        else:
            lane = replace(shape, form="scalar", lanes=1, packed=False)
        return lane, _layout(lane, self.rules)[0], lanes

    def leaf(self, place):
        """The :class:`ViewLeaf` the place ``place`` of a view designates."""
        (kind, view), (_, start), *rest = place.path
        assert kind == VIEW
        stepped = bool(rest) and rest[0][0] == INDEX and not _is_zero(rest[0][1])
        shape, terms, offset, swizzle = self.shape(view.type, stepped), [], 0, ""
        offset += _collect(start, 1, terms)
        for position, (step, value) in enumerate(rest):
            if swizzle:
                raise _ViewError("a part of a swizzle")
            if step == INDEX:
                part, stride = (
                    (shape, self.stride(shape))
                    if position == 0
                    else self._parts(shape)[:2]
                )
                offset += _collect(value, stride, terms)
                shape = part
            elif shape.form in ("struct", "union") and step == MEMBER:
                found = [m for m in self.members(shape) if m[0] == value]
                if not found:
                    raise _ViewError(value)
                shape, start_byte = found[0][1:]
                offset += start_byte
            else:
                lanes = lanes_of(shape)
                name = value if isinstance(value, str) else "".join(value)
                if lanes is None or not all(
                    _COMPONENTS.get(c, 4) < lanes for c in name
                ):
                    raise _ViewError(name)
                if len(name) == 1 and lanes > 1:
                    lane, stride, _count = self._parts(shape)
                    shape = lane
                    offset += _COMPONENTS[name] * stride
                elif len(name) > 1:
                    swizzle = name
        return ViewLeaf(shape, tuple(terms), offset, swizzle)

    def component(self, leaf, name):
        """The component ``name`` of the vector ``leaf``."""
        lane, stride, _count = self._parts(leaf.shape)
        return ViewLeaf(lane, leaf.terms, leaf.offset + _COMPONENTS[name] * stride)

    # Accesses -----------------------------------------------------------------------------------------------------

    @staticmethod
    def is_word(leaf):
        """Whether ``leaf`` is a 32-bit scalar."""
        return leaf.shape.form == "scalar" and leaf.shape.kind in _KIND_NAMES

    @staticmethod
    def word(leaf):
        """The word index of ``leaf`` as ``(factor, term)`` pairs and an offset; ``None`` if a term is not aligned."""
        if leaf.offset % 4 or any(factor % 4 for factor, _term in leaf.terms):
            return None
        terms = tuple((factor // 4, term) for factor, term in leaf.terms)
        return terms, leaf.offset // 4

    def helper(self, action, root, kind, shape):
        """The name of the function that loads or stores ``shape`` in the words of ``root``."""
        text = spelling(shape)
        key = (root, action, text)
        if key not in self.helpers:
            if isinstance(kind, _Shape):
                if not self._consists_of(shape, kind):
                    raise _WordsNeeded(root)
            elif action == "store" and kind != "u" and self._writes_parts(shape):
                raise _WordsNeeded(root)
            base = f"cgl_{action}_{_word(text)}_{root}"
            name, suffix = base, 1
            while name in self.names:
                name, suffix = f"{base}_{suffix}", suffix + 1
            self.names.add(name)
            write = self._load_text if action == "load" else self._store_text
            self.helpers[key] = (name, write(name, root, kind, shape))
        return self.helpers[key][0]

    def atomic_helper(self, operation, root, indexed=True, mine="f"):
        """The name of the function for the atomic ``operation`` on a word of ``root``, ``uint`` words.

        ``mine`` is the kind of the number that the program changes, a ``float`` or a signed integer.

        The word is exchanged until no other invocation changed it since it was read. Both comparisons are of bits, as
        C's compare-exchange compares memory.
        """
        text = _KIND_NAMES[mine]
        written = (_FLOAT_ATOMICS if mine == "f" else _SIGNED_ATOMICS).get(operation)
        back, bits = ("asfloat", "asuint") if mine == "f" else ("int", "uint")
        key = (root, operation, text)
        if key not in self.helpers:
            base = f"cgl_{operation}_{text}_{root}"
            name, suffix = base, 1
            while name in self.names:
                name, suffix = f"{base}_{suffix}", suffix + 1
            self.names.add(name)
            word = f"{root}[at >> 2u]" if indexed else root
            if operation == "atomicCompareExchangeWeak":
                function = (
                    f"bool {name}(uint at, inout {text} expected, {text} value) {{ "
                    f"uint old = {bits}(expected); uint seen = atomicCompSwap({word}, old, {bits}(value)); "
                    f"if (seen != old) {{ expected = {back}(seen); }} return seen == old; }}"
                )
            elif written is None:
                raise _ViewError(operation)
            else:
                function = (
                    f"{text} {name}(uint at, {text} value) {{ uint old = 0u; uint seen = {word}; "
                    "bool done = false; while (!done) { old = seen; "
                    f"seen = atomicCompSwap({word}, old, {bits}({written})); "
                    f"done = seen == old; }} return {back}(old); }}"
                )
            self.helpers[key] = (name, function)
        return self.helpers[key][0]

    def choosing_atomic_helper(self, operation, root, memories, mine):
        """The name of the function for the atomic ``operation`` on a word of one of ``memories``, told by its number.

        ``mine`` is the kind of the 32-bit number that the program changes. A memory is given as ``(name, number, kind
        of its words, whether they are an array)``.
        """
        text = _KIND_NAMES[mine]
        key = (root, operation, text)
        if key not in self.helpers:
            self.owners[root] = memories[0][0]
            result, given = _atomic_signature(operation, text)
            cases = []
            for memory, number, kind, indexed in memories:
                value = self._atomic_text(operation, memory, mine, kind, indexed)
                returned = "" if result == "void" else "return "
                cases.append((number, f"{returned}{value};"))
            # A null pointer is not followed, so the last memory needs no test of its own.
            *tested, (_number, last) = cases
            lines = [
                f"if (memory == {number}) {{ {access}{' return;' if result == 'void' else ''} }}"
                for number, access in tested
            ]
            base = f"cgl_{operation}_{text}_{root}"
            name, suffix = base, 1
            while name in self.names:
                name, suffix = f"{base}_{suffix}", suffix + 1
            self.names.add(name)
            parameters = ", ".join(["int memory", "uint at", *given])
            self.helpers[key] = (
                name,
                f"{result} {name}({parameters}) {{ {' '.join(lines)} {last} }}",
            )
        return self.helpers[key][0]

    def _atomic_text(self, operation, memory, mine, kind, indexed):
        """The atomic ``operation`` of :meth:`choosing_atomic_helper` on the word of ``memory`` at the byte ``at``."""
        word = f"{memory}[at >> 2u]" if indexed else memory
        given = _ATOMIC_PARAMETERS.get(operation, ("value",))
        if mine == kind:
            return f"{operation}({', '.join([word, *given])})"
        if operation not in (_BIT_ATOMICS if mine == "f" else SIGNLESS_ATOMICS):
            helper = self.atomic_helper(operation, memory, indexed, mine)
            return f"{helper}({', '.join(['at', *given])})"
        to_word, back = ("asuint", "asfloat") if mine == "f" else _SIGN_CASTS[mine]
        converted = [f"{to_word}({name})" for name in given]
        value = f"{operation}({', '.join([word, *converted])})"
        return value if operation == "atomicStore" else f"{back}({value})"

    def part_helper(self, action, shape):
        """The name of the function that loads the scalar ``shape`` at a byte address from the word that holds it, or
        that returns the word with a value stored there."""
        text = spelling(shape)
        if lanes_of(shape) != 1 or _scalar_of(shape)[1] >= 32:
            raise _ViewError(f"{text} in a variable")
        key = (None, action, text)
        if key not in self.helpers:
            base = "cgl_part_" + ("" if action == "load" else "set_") + text
            name, suffix = base, 1
            while name in self.names:
                name, suffix = f"{base}_{suffix}", suffix + 1
            self.names.add(name)
            if action == "load":
                value = self._value(shape, 0, lambda _offset: "word")
                function = f"{text} {name}(uint word, uint at) {{ return {value}; }}"
            else:
                ((_offset, size, bits),) = self._pieces(shape)
                mask, shift = f"{(1 << 8 * size) - 1}u", "((at & 3u) * 8u)"
                function = (
                    f"uint {name}(uint word, uint at, {text} value) "
                    f"{{ return (word & ~({mask} << {shift})) | ({bits} << {shift}); }}"
                )
            self.helpers[key] = (name, function)
        return self.helpers[key][0]

    def choosing_helper(self, action, root, memories, shape):
        """The name of the function that loads or stores ``shape`` in one of ``memories``, told by its number."""
        text = spelling(shape)
        key = (root, action, text)
        if key not in self.helpers:
            self.owners[root] = memories[0][0]
            loads = action == "load"
            calls = []
            for memory, number, kind in memories:
                called = self.helper(action, memory, kind, shape)
                access = f"return {called}(at);" if loads else f"{called}(at, value);"
                calls.append((number, access))
            # A null pointer is not followed, so the last memory needs no test of its own.
            *tested, (_number, last) = calls
            lines = [
                f"if (memory == {number}) {{ {access}{'' if loads else ' return;'} }}"
                for number, access in tested
            ]
            name, suffix = f"cgl_{action}_{_word(text)}_{root}", 1
            base = name
            while name in self.names:
                name, suffix = f"{base}_{suffix}", suffix + 1
            self.names.add(name)
            result = f"{text} {name}(int memory, uint at)"
            if not loads:
                result = f"void {name}(int memory, uint at, {text} value)"
            self.helpers[key] = (
                name,
                f"{result} {{ {' '.join(lines)} {last} }}",
            )
        return self.helpers[key][0]

    def functions(self):
        """The parsed helper functions, each with the root it reads."""
        # Share lexer and parser setup, keeping the temporary token stream
        # bounded even for programs with thousands of specialized helpers.
        batch_size = 32
        items = list(self.helpers.items())
        result = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            functions = _parse_helpers(text for _, (_, text) in batch)
            for (key, _), function in zip(batch, functions, strict=True):
                result.append((self.owners.get(key[0]) or key[0], function))
        return result

    def _consists_of(self, shape, element):
        """Whether every scalar of ``shape`` is one like the narrow scalar ``element``."""
        if shape.form in ("struct", "union"):
            return False
        if shape.form == "array":
            return self._consists_of(shape.element, element)
        return _scalar_of(shape) == _scalar_of(element)

    def _element_text(self, root, element, offset):
        """The element of ``root``, which holds the narrow scalar ``element``, at the byte ``at + offset``."""
        address = f"at + {offset}u" if offset else "at"
        if self.stride(element) == 1:
            return f"{root}[{address}]"
        return f"{root}[({address}) >> 1u]" if offset else f"{root}[at >> 1u]"

    def _load_text(self, name, root, kind, shape):
        own = isinstance(kind, _Shape)

        def word(offset):
            if own:
                return self._element_text(root, kind, offset)
            if root in self.blocks:
                index = f"({_index_text(offset)})"
                return f"{root}[{index} >> 2u][{index} & 3u]"
            return _word_text(root, kind, offset)

        if lanes_of(shape) is not None:
            body = f"return {self._value(shape, 0, word, own)};"
        else:
            parts = [
                f"loaded{path} = {self._value(part, offset, word, own)};"
                for part, offset, path in self._vectors(shape, 0, "")
            ]
            body = f"{spelling(shape)} loaded; {' '.join(parts)} return loaded;"
        return f"{spelling(shape)} {name}(uint at) {{ {body} }}"

    def _vectors(self, shape, offset, path):
        """``(shape, byte offset, path)`` of the scalars and vectors in ``shape``."""
        if lanes_of(shape) is not None:
            yield shape, offset, path
        elif shape.form == "struct":
            for name, member, start in self.members(shape):
                yield from self._vectors(member, offset + start, f"{path}.{name}")
        elif shape.form == "union":
            yield _union_words(shape), offset, f"{path}.{shape.kind}"
        else:
            part, stride, count = self._parts(shape)
            for index in range(count):
                yield from self._vectors(
                    part, offset + index * stride, f"{path}[{index}]"
                )

    def _value(self, shape, offset, word, own=False):
        """The text of the scalar or vector at ``at + offset``. ``word`` gives the word there, or the scalar itself
        where the buffer has its ``own`` elements."""
        if lanes_of(shape) != 1:
            lane, stride, lanes = self._parts(shape)
            values = [
                self._value(lane, offset + index * stride, word, own)
                for index in range(lanes)
            ]
            return f"{spelling(shape)}({', '.join(values)})"
        if own:
            return word(offset)
        kind, bits = _scalar_of(shape)
        if bits == 32:
            return word(offset) if kind == "u" else f"{_CAST[kind]}({word(offset)})"
        if bits == 64:
            joined = f"(uint64({word(offset)}) | (uint64({word(offset + 4)}) << 32))"
            return joined if kind == "u" else f"int64({joined})"
        width = 8 if kind == "b" else bits
        part = f"({word(offset)} >> ({_place_text(offset)} * 8u))"
        if kind == "i":
            shift = 32 - width
            return f"{spelling(shape)}(int({part} << {shift}u) >> {shift})"
        part = f"({part} & {(1 << width) - 1}u)"
        if kind == "b":
            return f"({part} != 0u)"
        if kind == "f":
            return f"float16(unpackHalf2x16({part}).x)"
        if kind == "bf":  # The upper half of a binary32 value.
            return f"bfloat16(asfloat({part} << 16u))"
        return f"{spelling(shape)}({part})"

    def _scalars(self, shape, offset, value):
        """``(kind, bits, byte offset, text)`` of every scalar of the value ``value``."""
        if shape.form == "struct":
            for name, member, start in self.members(shape):
                yield from self._scalars(member, offset + start, f"{value}.{name}")
        elif shape.form == "union":
            words = _union_words(shape)
            yield from self._scalars(words, offset, f"{value}.{shape.kind}")
        elif lanes_of(shape) == 1:
            yield (*_scalar_of(shape), offset, value)
        else:
            part, stride, count = self._parts(shape)
            for index in range(count):
                yield from self._scalars(
                    part, offset + index * stride, f"{value}[{index}]"
                )

    def _pieces(self, shape, value="value"):
        """``(byte offset, bytes, uint text)`` of the parts of words that a store of ``shape`` writes."""
        for kind, bits, offset, text in self._scalars(shape, 0, value):
            if bits == 32:
                yield offset, 4, f"{_TO_WORD[kind]}({text})"
            elif bits == 64:
                yield offset, 4, f"uint(uint64({text}) & uint64(4294967295u))"
                yield offset + 4, 4, f"uint(uint64({text}) >> 32)"
            elif kind == "b":
                yield offset, 1, f"uint({text})"
            elif kind == "f":
                packed = f"packHalf2x16(vec2(float({text}), 0.0))"
                yield offset, 2, f"({packed} & 65535u)"
            elif kind == "bf":
                yield offset, 2, f"(asuint(float({text})) >> 16u)"
            else:
                mask = (1 << bits) - 1
                yield offset, bits // 8, f"(uint({text}) & {mask}u)"

    def _words(self, shape):
        """The pieces of a store by word: ``(byte offset, whole, pieces)``.

        Where the type's alignment is less than a word, which bytes share a word is not known here, and each piece is
        a word access of its own.
        """
        aligned = _layout(shape, self.rules)[1] % 4 == 0
        words = {}
        for offset, size, text in self._pieces(shape):
            words.setdefault(offset // 4 * 4 if aligned else offset, []).append(
                (offset, size, text)
            )
        return [
            (offset, sum(size for _o, size, _t in pieces) == 4, pieces)
            for offset, pieces in words.items()
        ]

    def _writes_parts(self, shape):
        return any(not whole for _offset, whole, _pieces in self._words(shape))

    def _store_text(self, name, root, kind, shape):
        if isinstance(kind, _Shape):
            body = " ".join(
                f"{self._element_text(root, kind, offset)} = {text};"
                for _kind, _bits, offset, text in self._scalars(shape, 0, "value")
            )
            return f"void {name}(uint at, {spelling(shape)} value) {{ {body} }}"
        lines = []
        for offset, whole, pieces in self._words(shape):
            word = f"{root}[{_index_text(offset)}]"
            if whole:
                value = " | ".join(
                    f"({text} << {(start % 4) * 8}u)" if start % 4 else text
                    for start, _size, text in pieces
                )
                lines.append(f"{word} = {_from_uint(kind, value)};")
                continue
            for start, size, text in pieces:
                shift = f"({_place_text(start)} * 8u)"
                mask = (1 << (8 * size)) - 1
                lines.append(f"atomicAnd({word}, ~({mask}u << {shift}));")
                lines.append(f"atomicOr({word}, {text} << {shift});")
        body = " ".join(lines)
        return f"void {name}(uint at, {spelling(shape)} value) {{ {body} }}"


_CAST = {"f": "asfloat", "i": "int"}


def _word(text):
    """The type ``text`` in a function's name: ``vec4_2`` for ``vec4[2]``."""
    return text.replace("[", "_").replace("]", "")


def _from_uint(kind, text):
    return text if kind == "u" else f"{_FROM_UINT[kind]}({text})"


def _index_text(offset):
    return f"(at + {offset}u) >> 2u" if offset else "at >> 2u"


def _place_text(offset):
    """The byte of its word that ``at + offset`` is."""
    return f"((at + {offset}u) & 3u)" if offset % 4 else "(at & 3u)"


def _word_text(root, kind, offset):
    word = f"{root}[{_index_text(offset)}]"
    return word if kind == "u" else f"{_TO_WORD[kind]}({word})"


def _is_zero(terms):
    """Whether the sum of the index ``terms`` is known to be 0."""
    others = []
    return _collect(terms, 1, others) == 0 and not others


def _collect(terms, factor, collected):
    """Append the ``(factor, term)`` pairs of ``factor`` times the sum ``terms``; returns its constant part."""
    constant = 0
    for sign, term in terms:
        scale = factor if sign == "+" else -factor
        if isinstance(term, Scaled):
            constant += _collect(term.terms, scale * term.factor, collected)
            continue
        value = literal_int(term)
        if value is not None:
            constant += scale * value
        else:
            collected.append((scale, term))
    return constant


def word_kind(value_type):
    """The kind of the 32-bit scalar elements of ``value_type`` (a buffer, an array or a scalar), or ``None``."""
    element = value_type
    if isinstance(value_type, Buffer):
        element = value_type.element
    elif isinstance(value_type, A.ArrayType):
        element = value_type.element_type
    scalar = type_from_node(element)
    if scalar is None or scalar.bits != 32 or scalar.lanes != 1:
        return None
    return scalar.kind


def own_elements(views, value_type):
    """The shape of the 8- or 16-bit scalars that ``value_type``, a buffer or an array, holds, or ``None``."""
    if isinstance(value_type, Buffer):
        element = value_type.element
    elif isinstance(value_type, A.ArrayType):
        element = value_type.element_type
    else:
        return None
    if getattr(element, "name", None) == "void":
        return None  # ``device void*`` has bytes of no type, which are read as words.
    try:
        shape = views.shape(element)
    except _ViewError:
        return None
    narrow = lanes_of(shape) == 1 and _scalar_of(shape)[1] in (8, 16)
    return shape if narrow else None


def converted(shape_kind, kind, value):
    """The word ``value`` of a ``kind`` buffer as a scalar of ``shape_kind``."""
    if shape_kind == kind:
        return value
    if shape_kind == "f":
        return call("asfloat", [value])
    if kind == "f":
        return call("asuint" if shape_kind == "u" else "asint", [value])
    return call(_KIND_NAMES[shape_kind], [value])


def _word_count(count, stride):
    """The words that ``count`` elements of ``stride`` bytes take."""

    def number(value):
        return A.LiteralNode(value, A.PrimitiveType("int"))

    known = literal_int(count)
    if known is not None:
        return number(-(-known * stride // 4))
    if (
        isinstance(count, A.BinaryOpNode)
        and count.operator == "/"
        and literal_int(count.right) == stride
    ):
        return A.BinaryOpNode(count.left, "/", number(4))
    size = A.BinaryOpNode(count, "*", number(stride))
    return A.BinaryOpNode(A.BinaryOpNode(size, "+", number(3)), "/", number(4))


def declare_block_words(block, views):
    """Declare the constant block ``block``, which holds one structure, as the words of the same bytes."""
    member = block.members[0]
    size = views.stride(views.shape(member.member_type, stepped=False))
    count = A.LiteralNode(-(-size // 16), A.PrimitiveType("int"))
    member.member_type = A.ArrayType(A.NamedType("uvec4"), count)
    member.attributes = [a for a in member.attributes or [] if a.name != "packed"]
    block.attributes = [a for a in block.attributes if a.name != "buffer_layout"]


def declare_words(declaration, stride):
    """Declare the buffer or array ``declaration`` as ``uint`` words; ``stride`` is its element's bytes."""
    declared = declaration.var_type
    size = getattr(declared, "size", None)
    if isinstance(declared, A.ArrayType):
        size = _word_count(size, stride)
    _declare_elements(declaration, A.PrimitiveType("uint"), size)


def declare_wide(declaration, kind):
    """Declare the buffer ``declaration`` of 64-bit integers as signed or unsigned ones, by ``kind``."""
    element = A.PrimitiveType({"i": "int64", "u": "uint64"}[kind])
    size = getattr(declaration.var_type, "size", None)
    _declare_elements(declaration, element, size)


def _declare_elements(declaration, element, size):
    declared = declaration.var_type
    if isinstance(declared, A.ArrayType):
        declaration.var_type = A.ArrayType(element, size)
    elif isinstance(declared, A.PointerType):
        declaration.var_type = copy.copy(declared)
        declaration.var_type.pointee_type = element
    else:
        declaration.var_type = A.NamedType(declared.name, [element])
    if getattr(declaration, "vtype", None) is not None:
        declaration.vtype = declaration.var_type
    declaration.attributes = [
        a for a in declaration.attributes or [] if a.name != "buffer_layout"
    ]
