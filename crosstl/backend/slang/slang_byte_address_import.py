"""Typed accesses of Slang's byte-address buffers, written as accesses of 32-bit words.

``buffer.Load<T>(address)`` reads the bytes of a ``T`` and ``buffer.Store(address, value)`` writes those of ``value``;
neither converts a number. CrossGL's byte-address accesses move words, so ``Load<float3>`` becomes
``asfloat(buffer.Load3(address))``, and a structure, array, matrix or 64-bit integer is put together from its parts.
Slang lays such a value out with every member aligned to its own scalar size, and a matrix by columns.
"""

from __future__ import annotations

import copy
import re

from .slang_object_nodes import ObjectProblem, nodes_below, reference
from .slang_type_names import (
    array_element,
    literal_type,
    split_generic,
    vector_parts,
)
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["ByteAddressImport"]

_METHOD = re.compile(r"(Load|Store)(?:Aligned)?")
_MATRIX = re.compile(r"(\w+?)([1-4])x([1-4])")
_WORDS = {"float": "asfloat", "int": "asint", "uint": None, "bool": "bool"}
_LONG = ("int64_t", "uint64_t", "double")


def _offset(address, offset):
    if not offset:
        return copy.deepcopy(address)
    if literal_type(address) in ("int", "uint") and str(address).isdigit():
        return str(int(address) + offset)
    return BinaryOpNode(copy.deepcopy(address), "+", str(offset))


class ByteAddressImport:
    """Methods of the importer in :mod:`.slang_object_import`."""

    def byte_address_method(self, node):
        """``("Load" or "Store", type)`` for a typed access of a byte-address buffer, or ``None``."""
        name, arguments = split_generic(node.method)
        match = _METHOD.fullmatch(name)
        if match is None or "ByteAddressBuffer" not in str(self.type_of(node.object)):
            return None
        kind = match.group(1)
        if len(node.args) != (1 if kind == "Load" else 2):
            return None
        if arguments:
            return kind, self.resolved(arguments[0])
        if kind == "Load":
            return None
        value = self.type_of(node.args[1])
        if value is None:
            raise ObjectProblem("a byte-address Store of a value of unknown type")
        return kind, value

    def _word_type(self, kind):
        """``(scalar, lanes)`` of a type that one word access holds."""
        parts = vector_parts(kind) or (kind, "1")
        return (parts[0], int(parts[1])) if parts[0] in _WORDS else None

    def byte_size(self, kind):
        """``(size, alignment)`` in bytes."""
        element = array_element(kind)
        if element is not None:
            size, alignment = self.byte_size(element)
            count = self.count(kind)
            if count is None:
                raise ObjectProblem(f"a byte-address access of the type '{kind}'")
            return size * count, alignment
        struct = self.struct_of(kind)
        if struct is not None:
            offset, widest = 0, 1
            for _, _, end, alignment in self._members(struct):
                offset, widest = end, max(widest, alignment)
            return -(-offset // widest) * widest, widest
        matrix = _MATRIX.fullmatch(kind)
        if matrix:
            size, alignment = self.byte_size(matrix.group(1))
            return size * int(matrix.group(2)) * int(matrix.group(3)), alignment
        scalar, lanes = vector_parts(kind) or (kind, "1")
        if scalar in _WORDS:
            return 4 * int(lanes), 4
        if scalar in _LONG:
            return 8 * int(lanes), 8
        raise ObjectProblem(f"a byte-address access of the type '{kind}'")

    def _members(self, struct):
        """``(member, offset, end, alignment)`` of each field."""
        offset = 0
        for member in self.fields(struct):
            size, alignment = self.byte_size(self.member_type(member))
            offset = -(-offset // alignment) * alignment
            yield member, offset, offset + size, alignment
            offset += size

    def _elements(self, kind):
        """``(scalar, row, column, offset)`` of the elements of a matrix, by rows; the bytes go by columns."""
        scalar, rows, columns = _MATRIX.fullmatch(kind).groups()
        size = self.byte_size(scalar)[0]
        return [
            (scalar, row, column, (column * int(rows) + row) * size)
            for row in range(int(rows))
            for column in range(int(columns))
        ]

    def typed_load(self, node, kind):
        address = self.expression(node.args[0])
        target = self.expression(node.object)
        if self._word_type(kind) is None:
            address = self._kept(address)
        return self._loaded(target, address, kind, 0)

    def _kept(self, address):
        """``address`` as something that can be read more than once."""
        if not any(
            isinstance(item, (AssignmentNode, FunctionCallNode, MethodCallNode))
            or (isinstance(item, UnaryOpNode) and "CREMENT" in str(item.op))
            for item in nodes_below(address)
        ):
            return address
        kept = VariableNode("uint", self.temporary())
        self.before.append(AssignmentNode(kept, address))
        self.declare(kept)
        return reference(kept.name)

    def _loaded(self, target, address, kind, offset):
        word = self._word_type(kind)
        if word is not None:
            scalar, lanes = word
            words = MethodCallNode(
                copy.deepcopy(target),
                f"Load{lanes if lanes > 1 else ''}",
                [_offset(address, offset)],
            )
            if scalar == "uint":
                return words
            if scalar == "bool":
                return BinaryOpNode(words, "!=", "0")
            return FunctionCallNode(_WORDS[scalar], [words])
        element = array_element(kind)
        if element is not None:
            stride = self.byte_size(element)[0]
            return InitializerListNode(
                [
                    self._loaded(target, address, element, offset + index * stride)
                    for index in range(self.count(kind))
                ]
            )
        struct = self.struct_of(kind)
        if struct is not None:
            return self.made(
                FunctionCallNode(
                    struct.name,
                    [
                        self._loaded(
                            target, address, self.member_type(member), offset + start
                        )
                        for member, start, _, _ in self._members(struct)
                    ],
                )
            )
        if _MATRIX.fullmatch(kind):
            return FunctionCallNode(
                kind,
                [
                    self._loaded(target, address, scalar, offset + start)
                    for scalar, _, _, start in self._elements(kind)
                ],
            )
        scalar, lanes = vector_parts(kind) or (kind, "1")
        self.byte_size(kind)
        parts = [
            self._long(target, address, scalar, offset + 8 * index)
            for index in range(int(lanes))
        ]
        return parts[0] if lanes == "1" else FunctionCallNode(kind, parts)

    def _long(self, target, address, scalar, offset):
        low, high = (
            MethodCallNode(copy.deepcopy(target), "Load", [_offset(address, start)])
            for start in (offset, offset + 4)
        )
        if scalar == "double":
            return FunctionCallNode("asdouble", [low, high])
        joined = BinaryOpNode(
            CastNode("uint64_t", low),
            "|",
            BinaryOpNode(CastNode("uint64_t", high), "<<", "32"),
        )
        return joined if scalar == "uint64_t" else CastNode(scalar, joined)

    def typed_store(self, node, kind):
        """The statements that store the bytes of the value."""
        value = self.expression(node.args[1], kind)
        address = self.expression(node.args[0])
        target = self.expression(node.object)
        if self._word_type(kind) is not None:
            if self.type_of(value) != kind:
                value = CastNode(kind, value)
            return self._stored(target, address, kind, value, 0)
        address = self._kept(address)
        kept = VariableNode(kind, self.temporary())
        written = [AssignmentNode(kept, value)]
        self.declare(kept)
        written += self._stored(target, address, kind, reference(kept.name), 0)
        return written

    def _stored(self, target, address, kind, value, offset):
        word = self._word_type(kind)
        if word is not None:
            scalar, lanes = word
            if scalar == "bool":
                if lanes > 1:
                    value = CastNode(f"uint{lanes}", value)
                else:
                    value = TernaryOpNode(value, "1u", "0u")
            elif scalar != "uint":
                value = FunctionCallNode("asuint", [value])
            return [self._store(target, address, lanes, value, offset)]
        element = array_element(kind)
        parts = []
        if element is not None:
            stride = self.byte_size(element)[0]
            parts = [
                (element, ArrayAccessNode(value, str(index)), index * stride)
                for index in range(self.count(kind))
            ]
        elif self.struct_of(kind) is not None:
            parts = [
                (self.member_type(member), MemberAccessNode(value, member.name), start)
                for member, start, _, _ in self._members(self.struct_of(kind))
            ]
        elif _MATRIX.fullmatch(kind):
            parts = [
                (
                    scalar,
                    ArrayAccessNode(
                        ArrayAccessNode(copy.deepcopy(value), str(row)), str(column)
                    ),
                    start,
                )
                for scalar, row, column, start in self._elements(kind)
            ]
        if parts:
            return [
                statement
                for part, item, start in parts
                for statement in self._stored(
                    target, address, part, copy.deepcopy(item), offset + start
                )
            ]
        scalar, lanes = vector_parts(kind) or (kind, "1")
        self.byte_size(kind)
        if scalar == "double":
            raise ObjectProblem("a byte-address Store of a 'double'")
        written = []
        for index in range(int(lanes)):
            item = value if lanes == "1" else MemberAccessNode(value, "xyzw"[index])
            words = CastNode("uint64_t", item)
            high = BinaryOpNode(words, ">>", "32")
            for start, half in ((0, words), (4, high)):
                written.append(
                    self._store(
                        target,
                        address,
                        1,
                        CastNode("uint", copy.deepcopy(half)),
                        offset + 8 * index + start,
                    )
                )
        return written

    def _store(self, target, address, lanes, value, offset):
        return MethodCallNode(
            copy.deepcopy(target),
            f"Store{lanes if lanes > 1 else ''}",
            [_offset(address, offset), value],
        )

    def nested_store(self, node, kind):
        written = self.typed_store(node, kind)
        if len(written) != 1:
            raise ObjectProblem(f"a byte-address Store of '{kind}' in an expression")
        return written[0]
