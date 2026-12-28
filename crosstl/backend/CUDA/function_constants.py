"""Calls through local constant pointers to CUDA and HIP function template instances.

For example, in ``constexpr Op f = Traits<N>::op; f(x);``, once the class
template is instantiated, its static constant can name a particular device
function. Only an unambiguous initializer and exclusively direct calls let
us dispense with the pointer. A use of its value needs a real pointer.
"""

from __future__ import annotations

from ..common_ast import FunctionCallNode, VariableNode
from .array_extents import integral_constant_declaration_value
from .keyword_renames import source_identifier_names
from .record_types import walk


def _initializer(variable, records):
    """The function named directly or by a static constant of the same type."""
    value = variable.value
    if not isinstance(value, str) or "::" not in value:
        return value, None
    owner, field = value.split("::", 1)
    for record in records:
        if record.name == owner:
            for member in record.members or []:
                if (
                    isinstance(member, VariableNode)
                    and member.name == field
                    and member.vtype == variable.vtype
                    and {"static", "constexpr"}.issubset(member.qualifiers or [])
                ):
                    return member.value, record
    return None, None


def member_scope(constants, record):
    """A static initializer sees constants of its class and program, even if the caller hides them."""
    scope = constants.new_scope()
    for member in record.members or []:
        if isinstance(member, VariableNode):
            value = integral_constant_declaration_value(member, scope)
            scope.declare(member.name, value)
    return scope


def _calls(function, index, name):
    """A later declaration, a hidden outer use or an escape rules out rewriting this name."""
    body = function.body
    calls = [
        node
        for node in walk(body[index + 1 :])
        if isinstance(node, FunctionCallNode) and node.name == name
    ]
    if not calls:
        return []
    # Account also for reads kept as text by either parser, e.g. template arguments.
    for call in calls:
        call.name = ""
    try:
        other = source_identifier_names(
            [function.params, *body[:index], *body[index + 1 :]]
        )
    finally:
        for call in calls:
            call.name = name
    return [] if name in other else calls


def resolve_function_constants(function, pointers, records, specialize):
    """Resolve top-level constant declarations after substituting class and function arguments."""
    if not pointers or not function.body:
        return
    kept = []
    for index, item in enumerate(function.body):
        if (
            isinstance(item, VariableNode)
            and item.vtype in pointers
            and "constexpr" in (item.qualifiers or [])
            and isinstance(item.name, str)
        ):
            target, owner = _initializer(item, records)
            if isinstance(target, str):
                calls = _calls(function, index, item.name)
                made = specialize(target, calls, owner) if calls else None
                if made is not None:
                    for call in calls:
                        call.name = made
                    continue
        kept.append(item)
    function.body[:] = kept
