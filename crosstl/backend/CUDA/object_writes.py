"""Whether a CUDA or HIP function can change an object that it names.

:func:`may_change` follows what names the object or a part of it: members, elements, ``*``, casts to a reference,
``?:`` and the comma. The object may change where such an expression is assigned, stepped or has its address taken. A
reference or a pointer to it is another name for it, so the uses of that name count too, in the function itself and in
the program's functions that get it as an argument. An argument passed by value is only read.

A use that cannot be followed counts as a change: a pointer stored in another variable, an argument of a function
object, and the text of a lambda or an ``asm`` statement.
"""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    InitializerListNode,
    MemberAccessNode,
    PostfixOpNode,
    RangeForNode,
    ReturnNode,
    TernaryOpNode,
    UnaryOpNode,
)

__all__ = ["may_change", "nodes", "texts"]

_WORD = re.compile(r"\w+")
_FIRST_EXTENT = re.compile(r"\[[^\[\]]*\]")
_VECTOR = re.compile(r"[a-z]+[1-4]")
_COMMA = "cuda_comma_expression"
# The type of a member whose declaration is not known.
_UNKNOWN = "?[]"
# Functions of the C++ library that take their argument by reference.
_TAKING_REFERENCES = frozenset(
    "swap exchange iter_swap ref cref tie forward forward_as_tuple move addressof atomic_ref".split()
)

# The fields of a node whose text is not an expression.
_OTHER_TEXT = frozenset(
    {"name", "vtype", "return_type", "member", "op", "operator", "operation", "linkage"}
)


def nodes(root):
    """Every node and list under ``root``, once."""
    pending, seen = [root], set()
    while pending:
        current = pending.pop()
        if isinstance(current, tuple):
            pending.extend(current)
            continue
        if not isinstance(current, (ASTNode, list)) or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(current if isinstance(current, list) else vars(current).values())


def texts(root):
    """``(owner, key, text)`` of each expression that ``root`` keeps as text."""
    for node in nodes(root):
        items = enumerate(node) if isinstance(node, list) else vars(node).items()
        for key, value in list(items):
            if isinstance(value, str) and key not in _OTHER_TEXT:
                yield node, key, value


def may_change(function, variable, functions, structures) -> bool:
    """Whether ``function`` may change its ``variable``, itself or through one of the program's ``functions``."""
    members = {
        str(item.name).rpartition("::")[2]: dict(
            map(_name_and_type, getattr(item, "members", None) or [])
        )
        for item in structures
    }
    return _Changes(functions, members).of(
        function, variable.name, str(variable.vtype).replace("&", "")
    )


def _name_and_type(declaration):
    if isinstance(declaration, dict):
        return declaration.get("name"), str(declaration.get("type"))
    return (
        getattr(declaration, "name", None),
        str(getattr(declaration, "vtype", _UNKNOWN)),
    )


def _bare_name(name) -> str:
    return str(name).partition("<")[0].rpartition("::")[2].strip()


def _memory_type(vtype) -> str | None:
    """The type of what a reference or a pointer of type ``vtype`` names, or ``None`` for a type of values."""
    if "*" in vtype:
        head, _star, tail = vtype.replace("&", "").rpartition("*")
        return f"{head.strip()}[]{''.join(_FIRST_EXTENT.findall(tail))}"
    if "&" in vtype or "[" in vtype:
        return vtype.replace("&", "").replace("()", "")
    return None


class _Changes:
    def __init__(self, functions, members):
        self.members = members
        self.functions, self.visited = {}, set()
        for function in functions:
            if function.body is not None:
                name = _bare_name(function.name)
                self.functions.setdefault(name, []).append(function)
        # Functions that the program only declares.
        self.undefined = {_bare_name(function.name) for function in functions} - set(
            self.functions
        )

    def of(self, function, name, vtype) -> bool:
        """Whether ``function`` may change the object of type ``vtype`` that it calls ``name``."""
        if name is None or (id(function), name, vtype) in self.visited:
            return False
        self.visited.add((id(function), name, vtype))
        return _Uses(self, function, name, vtype).change()


class _Uses:
    """The uses in ``function`` of the object that it calls ``name``."""

    def __init__(self, changes, function, name, vtype):
        self.changes, self.function = changes, function
        self.name, self.vtype = name, vtype

    def change(self) -> bool:
        if any(map(self._changed_by, nodes(self.function.body))):
            return True
        # A lambda keeps its body as text.
        return any(
            text != self.name and self.name in _WORD.findall(text)
            for _owner, _key, text in texts(self.function.body)
        )

    def _changed_by(self, node) -> bool:
        if isinstance(node, AssignmentNode):
            return self._part(node.left) is not None or self._gives_address(node.right)
        if isinstance(node, (UnaryOpNode, PostfixOpNode)):
            changes = node.op == "&" or "++" in node.op or "--" in node.op
            return changes and self._part(node.operand) is not None
        if isinstance(node, FunctionCallNode):
            return self._changed_by_call(node)
        if isinstance(node, RangeForNode):
            return "&" in str(node.vtype) and self._part(node.iterable) is not None
        if isinstance(node, ReturnNode):
            return self._bound(str(self.function.return_type), node.value)
        if isinstance(node, ASTNode) and hasattr(node, "vtype"):
            vtype, value = str(node.vtype), getattr(node, "value", None)
            other = None if isinstance(value, InitializerListNode) else value
            named = _memory_type(vtype) if self._part(other) is not None else None
            if named is None or "[" in vtype or "auto" in vtype:
                return self._bound(vtype, value)
            return self.changes.of(self.function, node.name, named)
        if "Asm" in type(node).__name__:
            return any(text == self.name for _owner, _key, text in texts(node))
        return False

    def _bound(self, vtype, value) -> bool:
        """Whether ``value`` gives something of type ``vtype`` that names the object from then on."""
        return self._gives_address(value) or (
            "&" in vtype and self._part(value) is not None
        )

    def _changed_by_call(self, call) -> bool:
        if not isinstance(call.name, str):
            return self._part(call.name) is not None or any(
                self._part(argument) is not None for argument in call.args or []
            )
        if call.name == _COMMA:
            return False
        name = _bare_name(call.name)
        called = self.changes.functions.get(name)
        unknown = (
            (called is None and name in _TAKING_REFERENCES)
            or name in self.changes.members
            or name in self.changes.undefined
            or any(
                getattr(node, "name", None) == name and hasattr(node, "vtype")
                for node in nodes(self.function)
            )
        )
        for index, argument in enumerate(call.args or []):
            part = self._part(argument)
            if part is None:
                continue
            if unknown:
                return True
            if called is None:
                if "[" in part:
                    return True
                continue
            for function in called:
                parameters = list(getattr(function, "params", None) or [])
                if index >= len(parameters):
                    return True
                parameter, vtype = _name_and_type(parameters[index])
                named = _memory_type(vtype)
                if named is None:
                    if "[" in part:
                        return True
                    continue
                # ``T& values`` is an array when the argument is one.
                named = part if "[" in part else named
                if self.changes.of(function, parameter, named):
                    return True
        return False

    def _gives_address(self, value) -> bool:
        """Whether ``value`` is an array of the object, or a pointer into one."""
        if isinstance(value, InitializerListNode):
            value = value.elements
        if isinstance(value, (list, tuple)):
            return any(map(self._gives_address, value))
        return "[" in (self._part(value) or "")

    def _part(self, expression) -> str | None:
        """The type of the part of the object that ``expression`` names, or ``None`` when it names another object.

        An array, or a pointer into one, has a type with an extent, such as ``int[2]``.
        """
        if isinstance(expression, str):
            return self.vtype if expression == self.name else None
        if isinstance(expression, MemberAccessNode):
            owner = self._part(expression.object)
            if owner is None:
                return None
            for word in _WORD.findall(owner):
                if word in self.changes.members:
                    known = self.changes.members[word]
                    return known.get(expression.member, _UNKNOWN)
                if _VECTOR.fullmatch(word):
                    return word[:-1]
            return _UNKNOWN
        if isinstance(expression, ArrayAccessNode):
            return self._element(expression.array)
        if isinstance(expression, UnaryOpNode):
            return self._element(expression.operand) if expression.op == "*" else None
        if isinstance(expression, CastNode):
            part, target = (
                self._part(expression.expression),
                str(expression.target_type),
            )
            if part is None or "&" in target:
                return part and target.replace("&", "").strip()
            return part if "[" in part else None
        if isinstance(expression, TernaryOpNode):
            parts = map(self._part, (expression.true_expr, expression.false_expr))
            return max((part for part in parts if part), key=len, default=None)
        if isinstance(expression, FunctionCallNode) and expression.name == _COMMA:
            return self._part(expression.args[-1])
        if isinstance(expression, BinaryOpNode):
            if expression.op == ",":
                return self._part(expression.right)
            parts = map(self._part, (expression.left, expression.right))
            return next((part for part in parts if "[" in (part or "")), None)
        return None

    def _element(self, array) -> str | None:
        part = self._part(array)
        if part is None or part == _UNKNOWN:
            return part
        # A pointer that is itself the object names another one.
        return _FIRST_EXTENT.sub("", part, count=1).strip() if "[" in part else None
