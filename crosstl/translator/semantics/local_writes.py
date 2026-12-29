"""Which user functions change nothing that their caller can see."""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, is_pure_callee, iter_functions
from .memory_places import root_name
from .rewrite import iter_subtree_nodes

_SHARED = frozenset({"static", "groupshared", "workgroup", "threadgroup", "shared"})


def _qualifiers(declaration):
    return {
        str(name).lower() for name in getattr(declaration, "qualifiers", None) or []
    }


def _program_variables(program):
    """The names of the variables that are declared outside the functions."""
    stages = getattr(program, "stages", None) or {}
    owners = [program, *(stages.values() if isinstance(stages, dict) else stages)]
    return {
        getattr(variable, "name", None)
        for owner in owners
        for table in ("global_variables", "local_variables")
        for variable in getattr(owner, table, None) or []
    }


def _own_variables(function, program_variables):
    """Name -> type of the parameters and locals whose storage ends with a call of ``function``."""
    own, shared = {}, set(program_variables)
    for node in [
        *(getattr(function, "parameters", None) or []),
        *iter_subtree_nodes(function.body),
    ]:
        if isinstance(node, A.ParameterNode):
            declared, reached = node.param_type, {"out", "inout"}
        elif isinstance(node, A.VariableNode):
            declared, reached = node.var_type, _SHARED
        else:
            continue
        if (
            declared is None
            or isinstance(declared, (A.PointerType, A.ReferenceType))
            or reached & _qualifiers(node)
        ):
            shared.add(node.name)
        else:
            own[node.name] = declared
    return {name: declared for name, declared in own.items() if name not in shared}


def _stays_inside(place, own):
    """Whether the l-value ``place`` is part of a variable of ``own``.

    An element is one of an array or a vector that is a variable itself: that of a member may be behind a pointer.
    """
    while not isinstance(place, A.IdentifierNode):
        if isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        elif isinstance(place, A.SwizzleNode):
            place = place.vector_expr
        elif isinstance(place, A.ArrayAccessNode):
            place = place.array_expr
            if not isinstance(place, A.IdentifierNode) or not isinstance(
                own.get(place.name), (A.ArrayType, A.VectorType, A.MatrixType)
            ):
                return False
        else:
            return False
    return place.name in own


def functions_writing_only_locals(program) -> frozenset:
    """Names of the user functions that assign to and step nothing but their own parameters and variables.

    ``rewrite.pure_user_function_names`` takes only functions that write nothing at all, whose calls may be repeated.
    Here a call leaves every variable of its caller and all memory as they are, but may be expensive. Overloads share
    a name, which counts when each of them qualifies. A recursive function, one with a ``discard`` and one that calls
    a function that does not qualify do not.
    """
    program_variables = _program_variables(program)
    by_name = {}
    for function in iter_functions(program):
        name = getattr(function, "name", None)
        if name:
            by_name.setdefault(name, []).append(function)
    decided = {}

    def qualifies(name, visiting):
        if name in decided:
            return decided[name]
        if name in visiting:
            return False
        visiting = visiting | {name}
        result = all(
            body_qualifies(function, visiting) for function in by_name.get(name, [])
        )
        decided[name] = result
        return result

    def body_qualifies(function, visiting):
        body = getattr(function, "body", None)
        if body is None:
            return False
        own = _own_variables(function, program_variables)
        for node in iter_subtree_nodes(body):
            if isinstance(node, A.AssignmentNode) and not _stays_inside(
                node.target, own
            ):
                return False
            if isinstance(node, A.IdentifierNode) and node.name == "discard":
                return False
            if (
                isinstance(node, A.UnaryOpNode)
                and node.op in {"++", "--"}
                and not _stays_inside(node.operand, own)
            ):
                return False
            if isinstance(node, A.FunctionCallNode):
                callee = call_name(node)
                if is_pure_callee(callee):
                    continue
                if callee in by_name and qualifies(callee, visiting):
                    continue
                return False
        return True

    return frozenset(name for name in by_name if qualifies(name, frozenset()))


def may_change(expression, place, harmless_functions, is_local) -> bool:
    """Whether evaluating ``expression`` may change the l-value ``place`` or an index that selects it.

    ``harmless_functions`` are those of :func:`functions_writing_only_locals`. Another function changes a variable
    for which ``is_local`` holds only when its call has that variable as an argument.
    """
    read = {
        node.name
        for node in iter_subtree_nodes(place)
        if isinstance(node, A.IdentifierNode)
    }
    protected = root_name(place) is not None and all(map(is_local, read))
    for node in iter_subtree_nodes(expression):
        if isinstance(node, A.AssignmentNode):
            written = {root_name(node.target)}
        elif isinstance(node, A.UnaryOpNode) and node.op in {"++", "--", "&"}:
            written = {root_name(node.operand)}
        elif isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if is_pure_callee(name) or name in harmless_functions:
                continue
            if not protected:
                return True
            written = {root_name(argument) for argument in node.arguments or []}
            written.discard(None)
        else:
            continue
        if None in written or read & written:
            return True
        if not protected and not all(map(is_local, written)):
            return True
    return False
