"""Slang functions of a type whose value slangc knows: its kind, its size and the hash of a string.

``__isInt<T>()``, ``__type_equals<T, U>()``, ``sizeof(T, Std430DataLayout)``, ``alignof(T)``, ``__naturalStrideOf<T>()``,
``countof(values)`` and ``getStringHash("name")`` become the literals slangc writes for them.
"""

from __future__ import annotations

import ast
import re

from .slang_object_nodes import ObjectProblem, node_name, nodes_below
from .slang_type_names import (
    array_element,
    array_length,
    split_generic,
    strip_array,
    vector_parts,
)
from .SlangAst import ArrayAccessNode, FunctionCallNode

__all__ = [
    "TYPE_QUERIES",
    "has_portable_size",
    "mark_sizes_of_parameters",
    "string_hash",
    "type_query",
]

_SIZES = {
    "bool": 1,
    "double": 8,
    "float": 4,
    "half": 2,
    "int": 4,
    "uint": 4,
    "intptr_t": 8,
    "uintptr_t": 8,
    **{
        f"{kind}{bits}_t": bits // 8
        for kind in ("int", "uint", "float")
        for bits in (8, 16, 32, 64)
    },
}
_FLOATS = {"half", "float", "double", "float16_t", "float32_t", "float64_t"}
_SIGNED = {"int", "int8_t", "int16_t", "int32_t", "int64_t", "intptr_t"}
_UNSIGNED = {f"u{name}" for name in _SIGNED}
_KINDS = {
    "__isBool": {"bool"},
    "__isCoopFloat": _FLOATS,
    "__isFloat": _FLOATS,
    "__isHalf": {"half", "float16_t"},
    "__isInt": _SIGNED | _UNSIGNED,
    "__isSignedInt": _SIGNED,
    "__isUnsignedInt": _UNSIGNED,
}
_LAYOUTS = {
    "CDataLayout": "c",
    "DefaultDataLayout": "natural",
    "ScalarDataLayout": "natural",
    "Std140DataLayout": "std140",
    "Std430DataLayout": "std430",
}
TYPE_QUERIES = frozenset(
    {
        *_KINDS,
        "__isVector",
        "__naturalAlignmentOf",
        "__naturalStrideOf",
        "__type_equals",
        "alignof",
        "countof",
        "getStringHash",
    }
)
_MATRIX = re.compile(r"(\w+?)([1-4])x([1-4])")


def string_hash(data: bytes) -> int:
    """The number ``getStringHash`` gives for a string."""
    value = 0
    for byte in data:
        value = (byte + (value << 6) + (value << 16) - value) & 0xFFFFFFFF
    return value


def _rounded(size, alignment):
    return -(-size // alignment) * alignment


def _matrix(name):
    """``(scalar, rows, columns)`` of a matrix type, or ``None``."""
    match = _MATRIX.fullmatch(name)
    if match and match[1] in _SIZES:
        return match[1], int(match[2]), int(match[3])
    base, arguments = split_generic(name)
    if base == "matrix" and arguments and len(arguments) >= 3:
        return arguments[0], int(arguments[1]), int(arguments[2])
    return None


class _Sizes:
    """Sizes and alignments in bytes under one of Slang's data layouts."""

    def __init__(self, importer, layout, bool_bytes=1):
        self.importer = importer
        self.layout = layout
        self.bool_bytes = bool_bytes
        self.blocks = layout in ("std140", "std430")

    def scalar(self, name):
        if name in self.importer.enums:
            return 4
        size = _SIZES.get(name)
        if size is None:
            raise ObjectProblem(f"the size of the type '{name}'")
        if name == "bool":
            return 4 if self.blocks else self.bool_bytes
        return size

    def vector(self, name, lanes):
        size = self.scalar(name)
        if self.blocks:
            return size * lanes, size * (4 if lanes == 3 else lanes)
        if self.layout == "aligned" and lanes in (2, 4):
            return size * lanes, size * lanes
        return size * lanes, size

    def repeated(self, size, alignment, count):
        """An array of ``count`` elements; its last one ends it, except in ``std140``."""
        if self.layout == "std140":
            alignment = _rounded(alignment, 16)
            return _rounded(size, alignment) * count, alignment
        stride = _rounded(size, alignment)
        whole = stride * count if self.layout == "c" else stride * (count - 1) + size
        return whole, alignment

    def of(self, name):
        name = self.importer.resolved(name)
        if name.endswith("*"):
            return 8, 8
        element = array_element(name)
        if element is not None:
            length = array_length(name)
            if not str(length).isdigit():
                length = self.importer.constant_value(length)
            return self.repeated(*self.of(element), int(length))
        parts = vector_parts(name)
        if parts:
            return self.vector(parts[0], int(parts[1]))
        matrix = _matrix(name)
        if matrix:
            kind, rows, columns = matrix
            if not self.blocks:
                return self.scalar(kind) * rows * columns, self.scalar(kind)
            return self.repeated(*self.vector(kind, rows), columns)
        struct = self.importer.struct_of(name)
        if struct is None:
            size = self.scalar(name)
            return size, size
        return self.structure(struct)

    def structure(self, struct):
        offset, largest = 0, 1
        for member in struct.members:
            if getattr(member, "is_property", False):
                continue
            kind = self.importer.member_type(member)
            size, alignment = self.of(kind)
            largest = max(largest, alignment)
            offset = _rounded(offset, alignment) + size
            if self.blocks and (
                array_element(kind) is not None
                or _matrix(self.importer.resolved(kind))
                or self.importer.struct_of(kind) is not None
            ):
                offset = _rounded(offset, alignment)
        if self.layout == "std140":
            largest = _rounded(largest, 16)
        if self.layout in ("std140", "c"):
            offset = _rounded(offset, largest)
        return offset, largest


def _hashed(text):
    """The number of a string literal as the source writes it."""
    raw = re.fullmatch(r'R"([^(]*)\((.*)\)\1"', text, re.S)
    if raw:
        return string_hash(raw[2].encode())
    if not (text.startswith('"') and text.endswith('"')):
        raise ObjectProblem("'getStringHash' of something other than a string literal")
    try:
        # Slang's escapes are C's, which Python's bytes share.
        value = ast.literal_eval(f"b{text}") if text.isascii() else text[1:-1].encode()
    except (SyntaxError, ValueError):
        raise ObjectProblem(f"the string {text}") from None
    if "\\u" in text.lower() or ("\\" in text and not text.isascii()):
        raise ObjectProblem(f"the string {text}")
    return string_hash(value)


def _spelled(node):
    """A type the parser read as an expression, such as ``Light[4]``."""
    if isinstance(node, ArrayAccessNode):
        return f"{_spelled(node.array)}[{_spelled(node.index)}]"
    return node_name(node) or str(node)


def has_portable_size(kind):
    """Whether ``kind`` is a number or a vector of two or four, whose size is that of CrossGL's ``sizeof``.

    Three components, truth values, matrices and structures take other sizes in other languages.
    """
    name, lanes = vector_parts(kind) or (kind, "1")
    return name in _SIZES and name != "bool" and str(lanes) in ("1", "2", "4")


def mark_sizes_of_parameters(copy, parameters):
    """Mark the sizes of ``parameters`` in the ``copy`` of a generic declaration.

    slangc computes them after it has specialized the generic, where a truth value takes four bytes instead of one.
    """
    for node in nodes_below(copy):
        if isinstance(node, FunctionCallNode) and node.name in ("sizeof", "alignof"):
            operands = {_spelled(argument) for argument in node.args}
            node.of_parameter = not operands.isdisjoint(parameters)


def type_query(importer, node):
    """The literal a call of one of these functions stands for, or ``None`` for any other call."""
    name, types = split_generic(node.name)
    if name not in TYPE_QUERIES and name != "sizeof" or name in importer.functions:
        return None
    if name == "getStringHash":
        (argument,) = node.args
        return f"{_hashed(node_name(argument) or str(argument))}u"
    if name == "countof":
        (argument,) = node.args
        kind = importer.type_of(argument) or node_name(argument)
        length = array_length(importer.resolved(kind))
        if not length:
            raise ObjectProblem("'countof' of something other than an array or a pack")
        return length
    if name in ("sizeof", "alignof"):
        written = [_spelled(item) for item in node.args]
        kind = importer.type_of(node.args[0]) or written[0]
        if name == "sizeof" and len(written) == 1:
            if has_portable_size(strip_array(importer.resolved(kind))):
                return None
        layout = _LAYOUTS.get(written[1] if len(written) > 1 else "DefaultDataLayout")
        if layout is None:
            raise ObjectProblem(f"the data layout '{written[1]}'")
        bool_bytes = 4 if getattr(node, "of_parameter", False) else 1
        size, alignment = _Sizes(importer, layout, bool_bytes).of(kind)
        return str(size if name == "sizeof" else alignment)
    types = [importer.resolved(item) for item in types or []]
    if name == "__type_equals":
        return "true" if types[0] == types[1] else "false"
    if name in ("__naturalStrideOf", "__naturalAlignmentOf"):
        size, alignment = _Sizes(importer, "aligned").of(types[0])
        return str(
            alignment if name.endswith("AlignmentOf") else _rounded(size, alignment)
        )
    parts = vector_parts(types[0])
    if name == "__isVector":
        return "true" if parts else "false"
    matrix = _matrix(types[0])
    element = parts[0] if parts else matrix[0] if matrix else types[0]
    return "true" if element in _KINDS[name] else "false"
