"""Functions that search memory and return a pointer to what they found, for targets without pointers.

::

    device float* find(device float* a, int n, float v) {
        for (int j = 0; j < n; ++j) { if (a[j] == v) return a + j; }
        return a;
    }

is more than an expression of its parameters, so :mod:`.returned_pointers` cannot write it where it is called. But each
pointer it returns points into the memory of one parameter. :func:`return_offsets` lets the function return how far that
is from the parameter, and adds the parameter's argument where it is called: ``find(w, 4, 3.0)`` becomes
``w + find(w, 4, 3.0)``. The passes for pointers write that as a buffer and an index.

A returned local, ``device float* p = a; while (*p != v) ++p; return p;``, is followed to the parameter ``a``. A
function that changes the parameter itself does so in a copy of it.

A function stays as it is, and is refused later, when it returns null, a pointer to a member, or pointers into the
memory of several parameters, and when an argument cannot be evaluated twice.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes
from .declaration_scopes import FreshNames
from .hub_types import call_name, iter_functions
from .rewrite import (
    call,
    child_slots,
    clone,
    get_child,
    is_pure,
    iter_subtree_nodes,
    pure_user_function_names,
    set_child,
)

__all__ = ["return_offsets"]

# Functions that return what others return are resolved this deep.
_DEPTH = 16
_BY_REFERENCE = frozenset({"inout", "out"})
_STEPS = frozenset({"++", "--"})


def return_offsets(program) -> int:
    """Let the functions of ``program`` that return a pointer into a parameter return its offset; returns how many."""
    changed = 0
    for _round in range(_DEPTH):
        named = {}
        for function in iter_functions(program):
            named.setdefault(function.name, []).append(function)
        found = [
            (function, *followed)
            for name, functions in named.items()
            for function in functions[:1]
            if len(functions) == 1
            and isinstance(function.return_type, A.PointerType)
            and not function.generic_params
            and isinstance(function.body, A.BlockNode)
            and (followed := _followed(function, named)) is not None
        ]
        if not found:
            break
        uses = {}
        for function in iter_functions(program):
            _add_calls(function, uses)
        names = FreshNames(program)
        pure = pure_user_function_names(iter_functions(program))
        converted = 0
        for function, position, returned in found:
            calls = uses.get(function.name, [])
            free = function.name in pure or not _writes_memory(function, pure)
            if calls and all(
                len(node.arguments) == len(function.parameters)
                and _repeatable(node.arguments[position], node, function, free)
                for _owner, _field, _key, node in calls
            ):
                _convert(function, position, returned, names)
                for owner, field, key, node in calls:
                    argument = clone(node.arguments[position])
                    set_child(owner, field, key, A.BinaryOpNode(argument, "+", node))
                converted += 1
                # The slots of a call inside another one's arguments are no longer where they were found.
                break
        if not converted:
            break
        changed += converted
    return changed


def _followed(function, named):
    """``(position, returns)``: the parameter that all pointers ``function`` returns point into, and the statements."""
    parameters = {
        parameter.name: position
        for position, parameter in enumerate(function.parameters or [])
        if isinstance(parameter.param_type, A.PointerType)
        and _BY_REFERENCE.isdisjoint(parameter.qualifiers or [])
    }
    roots = _roots(function, set(parameters), named)
    if roots is None:
        return None
    returned = [
        node for node in function_body_nodes(function) if isinstance(node, A.ReturnNode)
    ]
    origins = {_root(node.value, roots) for node in returned}
    if len(origins) != 1 or None in origins:
        return None
    position = parameters[origins.pop()]
    kinds = {
        _element(kind)
        for kind in (function.return_type, function.parameters[position].param_type)
    }
    return (position, returned) if len(kinds) == 1 else None


def _element(kind):
    """What ``kind`` points at, by which its pointers count."""
    return repr(kind.pointee_type)


def _roots(function, parameters, named):
    """Name -> the parameter whose memory that pointer of ``function`` points into, or ``None`` if one is unclear."""
    nodes = function_body_nodes(function)
    nodes = [inner for node in nodes for inner in iter_subtree_nodes(node)]
    locals_ = {}
    given = {}
    for node in nodes:
        if isinstance(node, A.VariableNode):
            if node.name in parameters:
                return None
            pointer = isinstance(node.var_type, A.PointerType)
            if locals_.setdefault(node.name, pointer) != pointer:
                return None
            if pointer and node.initial_value is not None:
                given.setdefault(node.name, []).append(node.initial_value)
        elif isinstance(node, A.AssignmentNode) and node.operator == "=":
            if isinstance(node.target, A.IdentifierNode):
                given.setdefault(node.target.name, []).append(node.value)
        elif isinstance(node, A.UnaryOpNode) and node.operator == "&":
            # Whoever has the address of a pointer may change it.
            if isinstance(node.operand, A.IdentifierNode):
                given.setdefault(node.operand.name, []).append(None)
        elif isinstance(node, A.FunctionCallNode):
            for name in _taken_by_reference(node, named):
                given.setdefault(name, []).append(None)
    roots = {name: name for name in parameters}
    unknown = {name for name, pointer in locals_.items() if pointer}
    found = True
    while found:
        found = False
        for name in sorted(unknown):
            origins = {_root(value, roots) for value in given.get(name, [])} - {None}
            if len(origins) == 1:
                roots[name] = origins.pop()
                unknown.discard(name)
                found = True
    # Now that all are known, each value that a pointer gets has to point into the same memory.
    for name, root in roots.items():
        if any(_root(value, roots) != root for value in given.get(name, [])):
            return None
    return roots


def _taken_by_reference(node, named):
    for function in named.get(call_name(node), []):
        for parameter, argument in zip(function.parameters or [], node.arguments or []):
            if isinstance(argument, A.IdentifierNode) and (
                isinstance(parameter.param_type, A.ReferenceType)
                or _BY_REFERENCE & set(parameter.qualifiers or [])
            ):
                yield argument.name


def _root(value, roots):
    """The parameter whose memory the pointer ``value`` points into, or ``None``."""
    if isinstance(value, A.IdentifierNode):
        return roots.get(value.name)
    if isinstance(value, A.BinaryOpNode) and value.operator in ("+", "-"):
        left = _root(value.left, roots)
        if value.operator == "-":
            return left if _root(value.right, roots) is None else None
        return left or _root(value.right, roots)
    if isinstance(value, A.UnaryOpNode) and value.operator in _STEPS:
        return _root(value.operand, roots)
    if isinstance(value, A.UnaryOpNode) and value.operator == "&":
        element = value.operand
        if isinstance(element, A.ArrayAccessNode):
            return _root(element.array_expr, roots)
    if isinstance(value, A.TernaryOpNode):
        origins = {_root(value.true_expr, roots), _root(value.false_expr, roots)}
        return origins.pop() if len(origins) == 1 else None
    return None


def _add_calls(node, uses):
    """Add ``(owner, field, key, call)`` for each call under ``node``, the inner ones first."""
    for field, key in child_slots(node):
        child = get_child(node, field, key)
        _add_calls(child, uses)
        if isinstance(child, A.FunctionCallNode):
            uses.setdefault(call_name(child), []).append((node, field, key, child))


def _repeatable(argument, node, function, free):
    """Whether ``argument`` has the same value before and after the call ``node`` of ``function``.

    ``free`` tells that the function writes no memory but its own variables.
    """
    if not is_pure(argument):
        return False
    written = {
        inner.name
        for given, parameter in zip(node.arguments, function.parameters)
        if _BY_REFERENCE & set(parameter.qualifiers or [])
        for inner in iter_subtree_nodes(given)
        if isinstance(inner, A.IdentifierNode)
    }
    nodes = list(iter_subtree_nodes(argument))
    if any(
        isinstance(inner, A.IdentifierNode) and inner.name in written for inner in nodes
    ):
        return False
    return free or not _loads(argument)


def _loads(node):
    """Whether ``node`` reads memory, and does not only compute an address."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "&":
        element = node.operand
        if isinstance(element, A.ArrayAccessNode):
            return _loads(element.array_expr) or _loads(element.index_expr)
        return not isinstance(element, A.IdentifierNode)
    if isinstance(node, (A.ArrayAccessNode, A.PointerAccessNode)) or (
        isinstance(node, A.UnaryOpNode) and node.operator == "*"
    ):
        return True
    return any(_loads(get_child(node, *slot)) for slot in child_slots(node))


def _writes_memory(function, pure):
    """Whether ``function`` may write anything but the variables that it declares."""
    nodes = list(iter_subtree_nodes(function.body))
    own = {
        node.name
        for node in nodes
        if isinstance(node, A.VariableNode)
        and not isinstance(node.var_type, (A.PointerType, A.ReferenceType))
    }
    pointers = {
        node.name
        for node in nodes
        if isinstance(node, A.VariableNode) and isinstance(node.var_type, A.PointerType)
    } | {
        parameter.name
        for parameter in function.parameters or []
        if _BY_REFERENCE.isdisjoint(parameter.qualifiers or [])
    }
    for node in nodes:
        if isinstance(node, A.AssignmentNode):
            target = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in _STEPS:
            target = node.operand
        elif isinstance(node, A.FunctionCallNode):
            if call_name(node) in pure or is_pure(call(call_name(node), [])):
                continue
            return True
        else:
            continue
        if isinstance(target, A.IdentifierNode) and target.name in pointers:
            continue
        while isinstance(target, (A.ArrayAccessNode, A.MemberAccessNode)):
            target = (
                target.array_expr
                if isinstance(target, A.ArrayAccessNode)
                else target.object_expr
            )
        if not isinstance(target, A.IdentifierNode) or target.name not in own:
            return True
    return False


def _convert(function, position, returned, names):
    parameter = function.parameters[position]
    start = parameter.name
    if _is_changed(function, start):
        start = names.fresh(f"{parameter.name}_start")
        function.body.statements.insert(
            0,
            A.VariableNode(
                parameter.name,
                clone(parameter.param_type),
                A.IdentifierNode(start),
                qualifiers=list(parameter.qualifiers or []),
            ),
        )
        parameter.name = start
    function.return_type = A.PrimitiveType("int")
    for statement in returned:
        statement.value = _offset(statement.value, start)


def _is_changed(function, name):
    for node in iter_subtree_nodes(function.body):
        target = None
        if isinstance(node, A.AssignmentNode):
            target = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in _STEPS:
            target = node.operand
        if isinstance(target, A.IdentifierNode) and target.name == name:
            return True
    return False


def _offset(value, start):
    """How many elements the pointer ``value`` is behind the parameter ``start``."""
    if isinstance(value, A.IdentifierNode) and value.name == start:
        return A.LiteralNode(0, A.PrimitiveType("int"))
    if isinstance(value, A.TernaryOpNode):
        return A.TernaryOpNode(
            value.condition,
            _offset(value.true_expr, start),
            _offset(value.false_expr, start),
        )
    if isinstance(value, A.BinaryOpNode) and value.operator == "+":
        for pointer, distance in ((value.left, value.right), (value.right, value.left)):
            if isinstance(pointer, A.IdentifierNode) and pointer.name == start:
                return call("int", [distance])
    element = value.operand if isinstance(value, A.UnaryOpNode) else None
    if _is_element_of(value, element, start):
        return call("int", [element.index_expr])
    return call("int", [A.BinaryOpNode(value, "-", A.IdentifierNode(start))])


def _is_element_of(value, element, start):
    return (
        isinstance(element, A.ArrayAccessNode)
        and value.operator == "&"
        and isinstance(element.array_expr, A.IdentifierNode)
        and element.array_expr.name == start
    )
