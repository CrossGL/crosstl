"""``auto [q, r] = divide(a, b);`` of CUDA and HIP programs, as one declaration for each name ([dcl.struct.bind]).

The names stand for the members of a structure in their order, the lanes of a built-in vector or the elements of an
array. A binding by value reads a copy, and one by reference refers to the object itself, so ``auto &[x, y] = p;``
declares ``float &x = p.x;``. A binding of an object whose parts are not known is refused.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    PostfixOpNode,
    UnaryOpNode,
    VariableNode,
)
from .keyword_renames import source_identifier_names, unused_identifier_name
from .record_types import type_words, walk

__all__ = ["lower_structured_bindings"]

_NAMES = re.compile(r"\[\s*(\w+(?:\s*,\s*\w+)*)\s*\]")
_VECTOR = re.compile(
    r"((?:u?(?:char|short|int|long|longlong))|float|double|half)([2-4])"
)
_ARRAY = re.compile(r"(?P<element>[^\[\]]*)\[\s*(?P<count>\d+)\s*\]")
_LANE_TYPES = {
    "uchar": "unsigned char",
    "ushort": "unsigned short",
    "uint": "unsigned int",
    "ulong": "unsigned long long",
    "ulonglong": "unsigned long long",
    "long": "long long",
    "longlong": "long long",
}


def _parts(types, vtype, source):
    """``(access, type)`` for each part of an object ``source()`` of the type ``vtype``, or ``None``."""
    name = type_words(vtype)
    if name in types.members:
        return [
            (MemberAccessNode(source(), member), text)
            for member, text in types.members[name].items()
        ]
    vector = _VECTOR.fullmatch(name)
    if vector is not None:
        lane = _LANE_TYPES[vector[1]] if vector[1] in _LANE_TYPES else vector[1]
        return [
            (MemberAccessNode(source(), axis), lane)
            for axis in "xyzw"[: int(vector[2])]
        ]
    array = _ARRAY.fullmatch(name)
    if array is not None:
        return [
            (ArrayAccessNode(source(), str(index)), array["element"].strip())
            for index in range(int(array["count"]))
        ]
    return None


def _is_place(node):
    """Whether ``node`` names an object, so that reading it twice gives the same one."""
    if not isinstance(node, (str, MemberAccessNode, ArrayAccessNode, UnaryOpNode)):
        return False
    return not any(
        isinstance(item, (AssignmentNode, FunctionCallNode, PostfixOpNode))
        or (
            isinstance(item, UnaryOpNode)
            and any(sign in str(item.op) for sign in ("++", "--"))
        )
        for item in walk(node)
    )


class _Bindings:
    def __init__(self, program, types, refuse, language):
        self.types, self.refuse, self.language = types, refuse, language
        self.names = None
        self.program = program

    def object_name(self):
        if self.names is None:
            self.names = set(source_identifier_names(self.program))
        name = unused_identifier_name("bound", self.names)
        self.names.add(name)
        return name

    def lower(self, node, names, function):
        """The declarations that stand for the binding ``node`` of ``names``."""
        value, declared = node.value, str(node.vtype)
        vtype = self.types.type_of(value, function)
        by_reference = "&" in declared and _is_place(value)
        made, source = [], value
        if not _is_place(value):
            source = self.object_name()
            made.append(VariableNode(type_words(vtype), source, value))
        parts = vtype and _parts(self.types, vtype, lambda: copy.deepcopy(source))
        if (
            not parts
            or len(parts) != len(names)
            or any("[" in text for _, text in parts)
        ):
            self.refuse(
                f"{self.language} function '{function.name}' binds the names {', '.join(names)} to the parts of an "
                "object whose type is not known or that has other parts"
            )
            return [node]
        constant = "const " if "const" in declared.split() else ""
        for name, (access, text) in zip(names, parts):
            if by_reference and "&" not in text:
                text = f"{'' if text.startswith('const') else constant}{text} &"
            made.append(VariableNode(text, name, access))
        return made

    def visit(self, node, function):
        for item in walk(node):
            for value in vars(item).values():
                if not isinstance(value, list):
                    continue
                for index in range(len(value) - 1, -1, -1):
                    found = value[index]
                    if not isinstance(found, VariableNode) or found.value is None:
                        continue
                    names = _NAMES.fullmatch(str(found.name or ""))
                    if names is not None:
                        parts = [name.strip() for name in names[1].split(",")]
                        value[index : index + 1] = self.lower(found, parts, function)


def lower_structured_bindings(program, types, refuse, language="CUDA"):
    """Declare each name of the structured bindings of ``program``; ``types`` is a ``TypeReader`` for it."""
    bindings = _Bindings(program, types, refuse, language)
    for name in ("functions", "kernels", "statements"):
        for function in getattr(program, name, None) or []:
            if isinstance(function, FunctionNode) and function.body:
                bindings.visit(function, function)
