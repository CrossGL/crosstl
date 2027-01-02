"""Functions of a GLSL tessellation stage that use the stage's interface.

A GLSL function reads ``gl_TessCoord`` or ``gl_in`` and writes an output wherever it is declared. HLSL hands the same
values to the entry point as parameters, so :mod:`.hlsl_glsl_tessellation` rewrites them into the entry's variables:
the patch, the invocation, the structures the stage returns. It rewrites the functions that the entry calls the same
way, and :func:`pass_stage_values` gives each of them the variables it needs as parameters of the same names, which
every call passes on.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..semantics.declaration_scopes import ScopedRenamer
from ..semantics.hub_types import call_name
from ..semantics.stage_varyings import literal_int, slots
from .hlsl_glsl_invocation_ids import is_invocation_id

__all__ = [
    "identifier_names",
    "pass_stage_values",
    "separate_shadowing_names",
    "split_literal_levels",
]


def identifier_names(*bodies):
    """The names of the variables that ``bodies`` use."""
    return {
        node.name
        for body in bodies
        for _p, _f, _k, node in slots(body)
        if isinstance(node, A.IdentifierNode)
    }


def separate_shadowing_names(functions, names, taken):
    """Rename the parameters and locals of ``functions`` that hide a stage variable of ``names``."""
    renamer = ScopedRenamer(taken, lambda node: node.name in names)
    for function in functions:
        if function.body is None:
            continue
        renames = {}
        for parameter in function.parameters or []:
            if parameter.name in names:
                renames[parameter.name] = renamer.fresh(parameter.name)
                parameter.name = renames[parameter.name]
        renamer.statements(function.body.statements or [], renames)


def _calls(function, helpers):
    """The calls of ``function`` to one of ``helpers``, which maps names to lists of functions."""
    return [
        node
        for _p, _f, _k, node in slots(function.body)
        if isinstance(node, A.FunctionCallNode) and call_name(node) in helpers
    ]


def pass_stage_values(entry, functions, values):
    """Pass the variables of ``entry`` that ``functions`` use to them.

    ``values`` are parameters that declare those variables. Functions of one name take the same ones, so that a call
    finds the same overload as before. The parameters go in front, where an argument with a default value can't precede
    them.
    """
    helpers = {}
    for function in functions:
        helpers.setdefault(function.name, []).append(function)
    known = {value.name for value in values}
    needed = {
        name: identifier_names(*(function.body for function in overloads)) & known
        for name, overloads in helpers.items()
    }
    calls = {
        name: [call for function in overloads for call in _calls(function, helpers)]
        for name, overloads in helpers.items()
    }
    changed = True
    while changed:
        changed = False
        for name, found in calls.items():
            passed = set().union(*(needed[call_name(call)] for call in found))
            if passed - needed[name]:
                needed[name] |= passed
                changed = True
    for call in _calls(entry, helpers) + [
        call for found in calls.values() for call in found
    ]:
        # ``args`` aliases ``arguments`` on call nodes.
        call.arguments = call.args = [
            A.IdentifierNode(value.name)
            for value in values
            if value.name in needed[call_name(call)]
        ] + list(call.arguments or [])
    for name, overloads in helpers.items():
        for function in overloads:
            function.parameters = [
                copy.deepcopy(value) for value in values if value.name in needed[name]
            ] + list(function.parameters or [])


def _assignment(statement):
    if isinstance(statement, A.ExpressionStatementNode):
        statement = statement.expression
    return statement if isinstance(statement, A.AssignmentNode) else None


def _invocation_zero(guard, prefix, invocation, copies):
    """The guard must select exactly lane zero, even when the ID was copied."""
    condition = guard.condition
    if (
        guard.else_branch is not None
        or guard.else_if_conditions
        or not isinstance(guard.then_branch, A.BlockNode)
        or not isinstance(condition, A.BinaryOpNode)
        or condition.operator != "=="
    ):
        return False
    lane, zero = condition.left, condition.right
    if isinstance(lane, A.LiteralNode):
        lane, zero = zero, lane
    if not (
        isinstance(lane, A.IdentifierNode)
        and isinstance(zero, A.LiteralNode)
        and literal_int(zero) == 0
    ):
        return False
    if lane.name == invocation:
        return True
    # Only a declared, initialized copy that reaches this statement is safe.
    return lane.name in copies and any(
        isinstance(statement, A.VariableNode)
        and statement.name == lane.name
        and is_invocation_id(statement.initial_value, {invocation})
        for statement in prefix
    )


def _result_field(value, owner):
    """A scalar member or a constant-index element of an array member."""
    index = None
    if isinstance(value, A.ArrayAccessNode):
        if not isinstance(value.index_expr, A.LiteralNode):
            return None
        index = literal_int(value.index_expr)
        if index is None or index < 0:
            return None
        value = value.array_expr
    if (
        isinstance(value, A.MemberAccessNode)
        and isinstance(value.object_expr, A.IdentifierNode)
        and value.object_expr.name == owner
    ):
        return (value.member, index)
    return None


def _literal_return(helper, result, structs):
    """A function that only initializes and returns a local struct of float literals."""
    statements = getattr(helper.body, "statements", None)
    if not statements or len(statements) < 3:
        return {}
    local, returned = statements[0], statements[-1]
    if not (
        isinstance(local, A.VariableNode)
        and local.initial_value is None
        and not (local.qualifiers or local.attributes or local.resource_qualifiers)
        and isinstance(returned, A.ReturnNode)
        and isinstance(returned.value, A.IdentifierNode)
        and returned.value.name == local.name
    ):
        return {}
    types = (result.var_type, helper.return_type, local.var_type)
    if (
        not all(isinstance(t, A.NamedType) for t in types)
        or len({t.name for t in types}) != 1
    ):
        return {}
    matches = [
        s
        for s in structs or []
        if isinstance(s, A.StructNode) and s.name == local.var_type.name
    ]
    if len(matches) != 1:
        return {}
    required = set()
    for m in matches[0].members or ():
        t = m.member_type
        if (
            m.default_value is not None
            or m.attributes
            or m.resource_qualifiers
            or m.bit_width is not None
        ):
            return {}
        if isinstance(t, A.ArrayType):
            size = literal_int(t.size)
            if size is None or not 0 < size <= len(statements) - 2 - len(required):
                return {}
            required.update((m.name, i) for i in range(size))
            t = t.element_type
        else:
            required.add((m.name, None))
        if not isinstance(t, A.PrimitiveType) or t.name != "float":
            return {}
    if len(required) != len(statements) - 2:
        return {}
    values = {}
    for statement in statements[1:-1]:
        assignment = _assignment(statement)
        if (
            assignment is None
            or assignment.operator != "="
            or not isinstance(assignment.value, A.LiteralNode)
            or type(assignment.value.value) not in (int, float)
        ):
            return {}
        slot = _result_field(assignment.target, local.name)
        if slot not in required:
            return {}
        required.remove(slot)
        values[slot] = assignment.value
    return {} if required else values


def _returned_levels(prefix, writes, helpers, structs):
    """A lane-zero call followed by a complete set of copies from its returned fields."""
    local_names = {
        s.name
        for s in prefix
        if isinstance(s, A.VariableNode)
        and not (s.qualifiers or s.attributes or s.resource_qualifiers)
    }
    if not writes or not isinstance(writes[0], A.VariableNode):
        return None
    result = writes[0]
    call = result.initial_value
    if not (
        isinstance(call, A.FunctionCallNode)
        and isinstance(call.function, A.IdentifierNode)
        and not call.generic_args
        and not (result.qualifiers or result.attributes or result.resource_qualifiers)
        and all(
            isinstance(a, A.IdentifierNode) and a.name in local_names
            for a in call.arguments or ()
        )
    ):
        return None
    candidates = [h for h in helpers if h.name == call_name(call)]
    if len(candidates) != 1:
        return None
    helper = candidates[0]
    if (
        helper.generic_params
        or helper.attributes
        or helper.qualifiers
        or helper.is_unsafe
        or len(call.arguments or ()) != len(helper.parameters or ())
        or any(set(p.qualifiers or []) - {"in"} for p in helper.parameters or ())
    ):
        return None
    # Every field is a float, so copying its literal directly to a float
    # tessellation factor preserves the original conversion.
    fields = _literal_return(helper, result, structs)
    if not fields:
        return None
    replaced = []
    for statement in writes[1:]:
        assignment = _assignment(statement)
        if assignment is None or assignment.operator != "=":
            return None
        value = fields.pop(_result_field(assignment.value, result.name), None)
        if value is None:
            return None
        replaced.append(A.AssignmentNode(assignment.target, value))
    return None if fields else replaced


def split_literal_levels(body, names, levels, copies, *, helpers=(), structs=()):
    """Separate a straight-line control point computation from complete, literal factors.

    Use the already checked stage variables. Any read of a level, extra write, early
    exit or dynamic assignment keeps the original per-invocation replay.
    """
    statements = body.statements
    if (
        statements
        and isinstance(statements[-1], A.ReturnNode)
        and statements[-1].value is None
    ):
        statements = statements[:-1]
    if not statements:
        return None
    required = {(member, i) for member, width in levels.values() for i in range(width)}
    if isinstance(statements[-1], A.IfNode):
        guard = statements[-1]
        prefix = statements[:-1]
        if not _invocation_zero(guard, prefix, names["invocation"], copies):
            return None
        writes = guard.then_branch.statements
        if helpers:
            writes = _returned_levels(prefix, writes, helpers, structs)
            if writes is None:
                return None
    elif helpers:
        return None
    else:
        prefix, writes = statements[: -len(required)], statements[-len(required) :]
    if len(writes) != len(required):
        return None
    for statement in writes:
        assignment = _assignment(statement)
        if (
            assignment is None
            or assignment.operator != "="
            or not isinstance(assignment.value, A.LiteralNode)
            or type(assignment.value.value) not in (int, float)
        ):
            return None
        slot = _result_field(assignment.target, names["state"])
        if slot not in required:
            return None
        required.remove(slot)
    if any(
        not isinstance(stmt, A.VariableNode) and _assignment(stmt) is None
        for stmt in prefix
    ):
        return None
    point = A.BlockNode(prefix)
    if names["state"] in identifier_names(point):
        return None
    return point, A.BlockNode(writes)
