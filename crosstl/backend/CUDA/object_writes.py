"""Whether a CUDA or HIP function can change an object that it names.

:func:`may_change` follows what names the object or a part of it: members, elements, ``*``, casts to a reference,
``?:`` and the comma. The object may change where such an expression is assigned, stepped or has its address taken. A
reference or a pointer to it is another name for it, so the uses of that name count too, in the function itself and in
the program's functions that get it as an argument. An argument passed by value is only read.

A use that cannot be followed counts as a change: a pointer stored in another variable, an argument of a function
object, and the text of a lambda or an ``asm`` statement. A type alias stands for its type, and ``decltype`` for a
reference.
"""

from __future__ import annotations

import re
from functools import cached_property

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    InitializerListNode,
    MemberAccessNode,
    PostfixOpNode,
    RangeForNode,
    ReturnNode,
    TernaryOpNode,
    TypeAliasNode,
    UnaryOpNode,
)

__all__ = ["ObjectChanges", "nodes", "texts"]

_WORD = re.compile(r"\w+")
_TYPE_NAME = re.compile(r"(?:\w+\s*::\s*)*[A-Za-z_]\w*")
_TYPE_FUNCTION = re.compile(r"\bdecltype\b|_reference")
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


def _name_and_type(declaration):
    if isinstance(declaration, dict):
        return declaration.get("name"), str(declaration.get("type"))
    return (
        getattr(declaration, "name", None),
        str(getattr(declaration, "vtype", _UNKNOWN)),
    )


def _alias_type(node) -> str:
    extents = "".join(
        f"[{extent if isinstance(extent, str) else ''}]"
        for extent in getattr(node, "array_sizes", None) or []
    )
    return f"{node.alias_type}{getattr(node, 'declarator_type_suffix', '') or extents}"


class _Aliases:
    """The type aliases that are in scope at each node of a program."""

    def __init__(self, program):
        # The aliases in scope at a node, by its id, for the functions read so far.
        self.at, self.read = {}, set()
        self.everywhere, self.of_program = {}, {}
        inside = {
            id(node)
            for owner in nodes(program)
            if isinstance(owner, FunctionNode)
            or isinstance(getattr(owner, "members", None), list)
            for node in nodes(owner)
        }
        for node in nodes(program):
            if isinstance(node, TypeAliasNode):
                self.everywhere.setdefault(str(node.name), []).append(_alias_type(node))
                if id(node) not in inside:
                    self.of_program[str(node.name)] = _alias_type(node), None

    def spelled(self, vtype, function=None, node=None) -> str:
        """``vtype`` as ``node`` of ``function`` means it, with the types that its aliases stand for.

        Without a node, the type is the one of a parameter or a result.
        """
        if not self.everywhere:
            text = str(vtype)
        else:
            if function is not None and id(function) not in self.read:
                self.read.add(id(function))
                self._read(function.body, self.of_program)
            text = self._resolved(str(vtype), self.at.get(id(node), self.of_program))
        return f"{text}&" if _TYPE_FUNCTION.search(text) else text

    def _read(self, node, scope):
        """Note the scope at each node under ``node`` and return the one behind it."""
        if isinstance(node, (list, tuple)):
            inner = scope
            for item in node:
                inner = self._read(item, inner)
            return scope
        if not isinstance(node, ASTNode):
            return scope
        self.at[id(node)] = scope
        if isinstance(node, TypeAliasNode):
            return {**scope, str(node.name): (_alias_type(node), scope)}
        for value in vars(node).values():
            self._read(value, scope)
        return scope

    def _resolved(self, text, scope) -> str:
        def meaning(match):
            name = match[0]
            if name in scope:
                alias, outer = scope[name]
                # An alias of the program can use those before it, and none uses itself.
                return self._resolved(alias, self._without(name, outer))
            last = name.rpartition("::")[2].strip()
            if last == name or last not in self.everywhere:
                return name
            # ``Data::Ref``, whose structure is not looked up: a reference is the type that can change more.
            others = [
                self._resolved(alias, self._without(last, None))
                for alias in self.everywhere[last]
            ]
            return max(others, key=lambda text: _memory_type(text) is not None)

        return _TYPE_NAME.sub(meaning, text)

    def _without(self, name, scope):
        scope = self.of_program if scope is None else scope
        if name not in scope or scope[name][1] is not None:
            return scope
        return {key: alias for key, alias in scope.items() if key != name}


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


class ObjectChanges:
    """What the ``functions`` of ``program`` may do to the objects they name."""

    def __init__(self, program, functions):
        self.program = program
        self.functions, self.visited = {}, set()
        for function in functions:
            if function.body is not None:
                name = _bare_name(function.name)
                self.functions.setdefault(name, []).append(function)
        # Functions that the program only declares.
        self.undefined = {_bare_name(function.name) for function in functions} - set(
            self.functions
        )

    @cached_property
    def members(self):
        return {
            str(node.name).rpartition("::")[2]: dict(map(_name_and_type, node.members))
            for node in nodes(self.program)
            if hasattr(node, "name")
            and isinstance(getattr(node, "members", None), list)
        }

    @cached_property
    def aliases(self):
        return _Aliases(self.program)

    def may_change(self, function, variable) -> bool:
        """Whether ``function`` may change its ``variable``, itself or through another function."""
        self.visited = set()
        vtype = self.spelled(variable.vtype, function, variable).replace("&", "")
        return self.of(function, variable.name, vtype)

    def spelled(self, vtype, function=None, node=None) -> str:
        return self.aliases.spelled(vtype, function, node)

    def has_references(self, vtype, known=()) -> bool:
        """Whether the structure ``vtype`` keeps a reference to another object."""
        return any(
            "&" in member
            or (word not in known and self.has_references(member, (*known, word)))
            for word in _WORD.findall(vtype)
            for member in map(self.spelled, self.members.get(word, {}).values())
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

    def _spelled(self, vtype, node) -> str:
        return self.changes.spelled(vtype, self.function, node)

    def _changed_by(self, node) -> bool:
        if isinstance(node, AssignmentNode):
            return self._part(node.left) is not None or self._gives_address(node.right)
        if isinstance(node, (UnaryOpNode, PostfixOpNode)):
            changes = node.op == "&" or "++" in node.op or "--" in node.op
            return changes and self._part(node.operand) is not None
        if isinstance(node, FunctionCallNode):
            return self._changed_by_call(node)
        if isinstance(node, RangeForNode):
            reference = "&" in self._spelled(node.vtype, node)
            return reference and self._part(node.iterable) is not None
        if isinstance(node, ReturnNode):
            returned = self.changes.spelled(self.function.return_type)
            return self._bound(returned, node.value)
        if isinstance(node, ASTNode) and hasattr(node, "vtype"):
            value = getattr(node, "value", None)
            vtype = self._spelled(node.vtype, node)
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
        if self._gives_address(value):
            return True
        if isinstance(value, InitializerListNode):
            return self.changes.has_references(vtype) and self._lists_part(value)
        return "&" in vtype and self._part(value) is not None

    def _lists_part(self, value) -> bool:
        """Whether an element of the initializer list ``value`` names the object or a part of it."""
        if isinstance(value, InitializerListNode):
            return any(map(self._lists_part, value.elements))
        return self._part(value) is not None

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
            # ``change<int&>(hits)``
            or "&" in self._spelled(call.name, call)
            or any(
                getattr(node, "name", None) == name and hasattr(node, "vtype")
                for node in nodes(self.function)
            )
        )
        for index, argument in enumerate(call.args or []):
            part = self._part(argument)
            if part is None:
                if isinstance(argument, InitializerListNode) and self._lists_part(
                    argument
                ):
                    return True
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
                named = _memory_type(self.changes.spelled(vtype))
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
                    return self.changes.spelled(known.get(expression.member, _UNKNOWN))
                if _VECTOR.fullmatch(word):
                    return word[:-1]
            return _UNKNOWN
        if isinstance(expression, ArrayAccessNode):
            # ``0[hits]`` is ``hits[0]``, and an element that is only the index stays as it is.
            array = self._element(expression.array)
            return self._element(expression.index) if array is None else array
        if isinstance(expression, UnaryOpNode):
            return self._element(expression.operand) if expression.op == "*" else None
        if isinstance(expression, CastNode):
            part = self._part(expression.expression)
            target = self._spelled(expression.target_type, expression)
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
            if expression.op not in ("+", "-") or self._is_distance(expression):
                return None
            parts = map(self._part, (expression.left, expression.right))
            return next((part for part in parts if "[" in (part or "")), None)
        return None

    def _is_distance(self, expression) -> bool:
        """Whether ``expression`` is a number, the distance between two pointers."""
        return expression.op == "-" and self._is_pointer(expression.right)

    def _is_pointer(self, expression) -> bool:
        """Whether ``expression`` is known to be a pointer or an array."""
        if "[" in (self._part(expression) or ""):
            return True
        if isinstance(expression, str):
            return expression in self._pointers
        if isinstance(expression, CastNode):
            target = _memory_type(self._spelled(expression.target_type, expression))
            return "[" in (target or "")
        if isinstance(expression, UnaryOpNode):
            return expression.op == "&"
        if isinstance(expression, TernaryOpNode):
            return self._is_pointer(expression.true_expr)
        if isinstance(expression, BinaryOpNode) and expression.op in ("+", "-"):
            return not self._is_distance(expression) and any(
                map(self._is_pointer, (expression.left, expression.right))
            )
        return False

    @cached_property
    def _pointers(self):
        """The names that every declaration in the function gives a pointer or an array."""
        types = {}
        for parameter in getattr(self.function, "params", None) or []:
            name, vtype = _name_and_type(parameter)
            types.setdefault(name, []).append(self.changes.spelled(vtype))
        for node in nodes(self.function.body):
            if isinstance(node, ASTNode) and hasattr(node, "vtype"):
                vtype = self._spelled(node.vtype, node)
                if "auto" in vtype:
                    vtype = self._part(getattr(node, "value", None)) or vtype
                types.setdefault(node.name, []).append(vtype)
        return {
            name
            for name, spelled in types.items()
            if all("[" in (_memory_type(vtype) or "") for vtype in spelled)
        }

    def _element(self, array) -> str | None:
        part = self._part(array)
        if part is None or part == _UNKNOWN:
            return part
        # A pointer that is itself the object names another one.
        return _FIRST_EXTENT.sub("", part, count=1).strip() if "[" in part else None
