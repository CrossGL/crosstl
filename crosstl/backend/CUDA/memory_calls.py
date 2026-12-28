"""``memset`` and ``memcpy`` in CUDA and HIP device code, as assignments of elements.

No shading language has a function that fills or copies bytes. A call whose bytes are whole elements of the type that
its pointers have says the same as a loop over these elements, so :func:`lower_memory_calls` writes that loop, or one
assignment for one element. ``memcpy(&u, &f, sizeof(u))``, the way of C++ to read the bits of a value as another type,
becomes ``u = *(unsigned int*)&f``. An unsigned word copied from an array of bytes is assembled byte by byte, since
the array need not be word-aligned. The other calls stay, and the target refuses them.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    PostfixOpNode,
    UnaryOpNode,
    VariableNode,
)
from .keyword_renames import source_identifier_names
from .record_sizes import Layouts, operand_type
from .record_types import walk

__all__ = ["lower_memory_calls"]

_CALLS = {"memset": "memset", "memcpy": "memcpy"}
_CALLS.update({f"{space}::{name}": name for name in _CALLS for space in ("std", "")})
_QUALIFIERS = re.compile(r"\b(?:const|volatile|restrict|__restrict__|__restrict)\b")
_ARRAY = re.compile(r"([^\[\]*]+)\[[^\[\]]*\]")
_INTEGER = re.compile(r"(0[xX][0-9a-fA-F]+|\d+)[uUlL]*")
_INTEGER_TYPE = re.compile(
    r"(?:u?int(?:8|16|32|64)_t|(?:(?:un)?signed|char|short|int|long|uint|uchar|ushort|size_t)"
    r"(?: (?:char|short|int|long))*)"
)
_STATEMENT_FIELDS = ("body", "if_body", "else_body")


def lower_memory_calls(program, types, language="CUDA"):
    """Write the calls of ``memset`` and ``memcpy`` in ``program`` that move whole elements as assignments.

    ``types`` is a ``TypeReader``. This runs before the sizes of structures become numbers, so that the element count
    of ``n * sizeof(T)`` is ``n``.
    """
    functions = [
        item
        for name in ("functions", "kernels", "statements")
        for item in getattr(program, name, None) or []
        if isinstance(item, FunctionNode)
    ]
    index_name = None
    for function in functions:
        nodes = [function, *walk(function.body)]
        # Only calls in the body can be statements of a nested node. The
        # function itself can also hold statements outside its body.
        if not any(map(_is_memory_call, nodes)):
            nodes = (function,)
        for node in nodes:
            for field, value in list(getattr(node, "__dict__", {}).items()):
                statements = value if isinstance(value, list) else [value]
                if (isinstance(value, list) and field in ("args", "elements")) or (
                    not isinstance(value, list) and field not in _STATEMENT_FIELDS
                ):
                    continue
                for index, item in enumerate(statements):
                    if not _is_memory_call(item) or item.name in types.functions:
                        continue
                    if index_name is None:
                        index_name = _unused("cgl_element", program)
                        layouts = Layouts(program, language)
                    lowered = _Call(
                        item, layouts, types, function, index_name
                    ).lowered()
                    if isinstance(value, list):
                        value[index] = lowered
                    else:
                        setattr(node, field, lowered)


def _unused(name, program):
    used = set(source_identifier_names(program))
    while name in used:
        name += "_"
    return name


def _is_memory_call(node):
    return (
        isinstance(node, FunctionCallNode)
        and isinstance(node.name, str)
        and node.name in _CALLS
        and len(node.args or []) == 3
    )


class _Call:
    """One call, and what is known of its operands."""

    def __init__(self, node, layouts, types, function, index):
        self.node = node
        self.layouts = layouts
        self.types = types
        self.function = function
        self.index = index

    def lowered(self):
        """The statement that does what the call does, or the call."""
        target, source, size = self.node.args
        to = self.place(target)
        if to is None:
            return self.node
        place, kind = to
        width = self.layouts.layout(kind)
        factor, count = self.byte_count(size)
        if width is None or not factor or factor % width[0]:
            return self.node
        factor //= width[0]
        if count is None:
            count = str(factor)
        elif factor != 1:
            count = BinaryOpNode(count, "*", str(factor))
        if _CALLS[self.node.name] == "memset":
            value = self.filled(source, kind, width[0])
        else:
            value = self.copied(source, kind, width[0], count)
        if value is None:
            return self.node
        if count == "1":
            return AssignmentNode(place("0"), value("0"))
        if place("0") is place("1"):
            return self.node  # Bytes behind one variable.
        index = self.index
        return ForNode(
            VariableNode("int", index, "0"),
            BinaryOpNode(index, "<", count),
            UnaryOpNode("++", index),
            [AssignmentNode(place(index), value(index))],
        )

    def place(self, pointer):
        """``(element, type)`` of what ``pointer`` points to; ``element(i)`` is the expression of element ``i``."""
        while isinstance(pointer, CastNode) and _is_byte_pointer(pointer.target_type):
            pointer = pointer.expression
        if any(
            isinstance(node, (FunctionCallNode, AssignmentNode, PostfixOpNode))
            or (isinstance(node, UnaryOpNode) and "++" in str(node.op))
            or (isinstance(node, UnaryOpNode) and "--" in str(node.op))
            for node in walk([pointer])
        ):
            return None
        if isinstance(pointer, UnaryOpNode) and pointer.op == "&":
            operand = pointer.operand
            if isinstance(operand, ArrayAccessNode):
                found = self.place(operand.array)
                return None if found is None else _moved(found, operand.index)
            kind = self.element_type(self.types.type_of(operand, self.function))
            return None if kind is None else (lambda _index: operand, kind)
        if isinstance(pointer, BinaryOpNode) and pointer.op == "+":
            found = self.place(pointer.left)
            return None if found is None else _moved(found, pointer.right)
        given = _plain(self.types.type_of(pointer, self.function))
        array = _ARRAY.fullmatch(given)
        if array is not None:
            given = array[1]
        elif given.endswith("*"):
            given = given[:-1]
        else:
            return None
        kind = self.element_type(given)
        if kind is None:
            return None
        return lambda index: ArrayAccessNode(copy.deepcopy(pointer), index), kind

    def element_type(self, text):
        text = _plain(text).rstrip("& ")
        return None if not text or re.search(r"[*\[]|\bvoid\b", text) else text

    def byte_count(self, node):
        """``(factor, rest)`` with the value ``factor * rest`` of ``node``; ``rest`` is ``None`` when it is one."""
        if isinstance(node, str) and (number := _INTEGER.fullmatch(node.strip())):
            return int(number[1], 0), None
        if isinstance(node, FunctionCallNode) and node.name == "sizeof":
            text = operand_type(node.args[0], self.layouts, self.types, self.function)
            placed = None if text is None else self.layouts.layout(text)
            return (placed[0], None) if placed is not None else (1, node)
        if isinstance(node, CastNode) and _INTEGER_TYPE.fullmatch(
            _plain(node.target_type)
        ):
            return self.byte_count(node.expression)
        if isinstance(node, BinaryOpNode) and node.op == "*":
            (left, first), (right, second) = map(
                self.byte_count, (node.left, node.right)
            )
            if first is not None and second is not None:
                first = BinaryOpNode(first, "*", second)
            return left * right, second if first is None else first
        return 1, node

    def filled(self, byte, kind, size):
        """The value of an element of the type ``kind`` whose bytes are all ``byte``, for every index."""
        number = (
            _INTEGER.fullmatch(str(byte).strip()) if isinstance(byte, str) else None
        )
        if number is None:
            return None
        value = int(number[1], 0) & 255
        if value == 0:
            is_scalar = _INTEGER_TYPE.fullmatch(kind) or kind in ("float", "double")
            return lambda _index: "0" if is_scalar else FunctionCallNode(kind, [])
        if not _INTEGER_TYPE.fullmatch(kind) or size > 4:
            return None
        word = CastNode(kind, f"0x{f'{value:02x}' * size}u")
        return lambda _index: word

    def copied(self, source, kind, size, count):
        """The elements of ``source`` as values of the type ``kind``, by their index."""
        found = self.place(source)
        if found is None:
            return None
        place, given = found
        if self.canonical(given) == self.canonical(kind):
            return None if count != "1" and place("0") is place("1") else place
        if (
            count == "1"
            and size == 4
            and self.canonical(kind) in {"uint32_t", "unsigned int"}
            and self.canonical(given) in {"uint8_t", "unsigned char", "uchar"}
            and isinstance(source, (str, MemberAccessNode))
        ):
            array = _plain(self.types.type_of(source, self.function))
            layout = self.layouts.layout(array) if _ARRAY.fullmatch(array) else None
            if layout and layout[0] >= size:
                # Both CUDA and HIP lay out a word with the least significant byte first.
                word = CastNode(kind, place("0"))
                for index in range(1, size):
                    byte = CastNode(kind, place(str(index)))
                    word = BinaryOpNode(
                        word, "|", BinaryOpNode(byte, "<<", str(8 * index))
                    )
                return lambda _index: word
        placed = self.layouts.layout(given)
        if count != "1" or placed is None or placed[0] != size:
            return None
        return lambda index: UnaryOpNode(
            "*", CastNode(f"{kind}*", UnaryOpNode("&", place(index)))
        )

    def canonical(self, text):
        for _level in range(8):
            if text not in self.layouts.aliases:
                break
            text = _plain(self.layouts.aliases[text].alias_type)
        return "unsigned int" if text in {"unsigned", "uint"} else text


def _moved(found, offset):
    place, kind = found
    if place("0") is place("1"):
        return None

    def element(index):
        if index == "0":
            return place(copy.deepcopy(offset))
        return place(BinaryOpNode(copy.deepcopy(offset), "+", index))

    return element, kind


def _plain(text):
    return " ".join(_QUALIFIERS.sub(" ", str(text or "")).split()).replace(" *", "*")


def _is_byte_pointer(text):
    return _plain(text) in ("void*", "char*", "unsigned char*", "uint8_t*")
