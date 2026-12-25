"""Host constants that a target must leave off, because what they switch on has no form there.

Metal code can keep the use of an Apple object behind a function constant (MSL 4.1 section 5.8.1):

.. code-block:: c

    constant bool useRates [[function_constant(5)]];
    fragment half4 sky(..., constant rasterization_rate_map_data* rates [[buffer(7), function_constant(useRates)]]) {
        float2 at = position.xy;
        if (useRates) at = rasterization_rate_map_decoder(*rates).map_physical_to_screen_coordinates(at);

Every pipeline with ``useRates`` off is an ordinary program. :func:`switch_off_unsupported_constants` therefore writes
the program of those pipelines: it drops the branches the constant switches on, the entry parameters that exist only
with it, and the parameters through which functions pass them on. The constant stays, marked with the reason, and the
generators whose constants are macros the host defines (HLSL, GLSL) write a declaration behind it that does not compile
when the host switches it on. A constant that SPIR-V specializes could be switched on unnoticed, so such targets refuse
the program, as every target does when a use is left.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.specialization_constants import declares_specialization_id
from .constant_branches import drop_constant_branches
from .hub_types import call_name, iter_functions
from .rewrite import child_slot_list, get_child

__all__ = [
    "SWITCHED_OFF",
    "switch_off_unsupported_constants",
    "switched_off_reason",
]

# The annotation of a constant whose value has to be false, with the reason.
SWITCHED_OFF = "switched_off"
_GUARD = "function_constant"
_TARGETS = frozenset({"directx", "hlsl", "opengl", "glsl"})


def switched_off_reason(node) -> str | None:
    """Why the host has to give the constant that ``node`` declares the value false, or None."""
    return (getattr(node, "annotations", None) or {}).get(SWITCHED_OFF)


def switch_off_unsupported_constants(program, target, held_type, reason) -> None:
    """Rewrite ``program`` for its pipelines without the constants that guard entry parameters of a held type.

    ``held_type`` tells whether ``target`` has no form for the type of a parameter. The caller looks for uses that are
    left.
    """
    if target not in _TARGETS:
        return
    switches = _guarding_constants(program, held_type)
    if not switches:
        return
    before = [(node, node.attributes, node.initial_value) for node in switches]
    for node in switches:
        node.attributes = [
            a for a in node.attributes if not declares_specialization_id(_Holder(a))
        ]
        node.initial_value = A.LiteralNode(False, A.PrimitiveType("bool"))
    try:
        drop_constant_branches(program)
    finally:
        for node, attributes, value in before:
            node.attributes, node.initial_value = attributes, value
    _drop_parameters(program, held_type)
    for node in switches:
        node.annotations[SWITCHED_OFF] = reason


class _Holder:
    def __init__(self, attribute):
        self.attributes = [attribute]


def _guard_name(parameter):
    for attribute in getattr(parameter, "attributes", None) or []:
        arguments = getattr(attribute, "arguments", None) or []
        if getattr(attribute, "name", None) == _GUARD and len(arguments) == 1:
            return getattr(arguments[0], "name", None)
    return None


def _guarding_constants(program, held_type):
    """The declarations of the constants without a default that guard an entry parameter of a held type."""
    guards = {
        _guard_name(parameter)
        for function in iter_functions(program)
        for parameter in function.parameters
        if held_type(parameter.param_type)
    }
    return [
        node
        for node in program.global_variables or []
        if isinstance(getattr(node, "name", None), str)
        and node.name in guards
        and node.initial_value is None
        and declares_specialization_id(node)
    ]


def _drop_parameters(program, held_type):
    """Remove the parameters of a held type that nothing reads, and the arguments their calls pass."""
    functions = {}
    for function in iter_functions(program):
        functions.setdefault(function.name, []).append(function)
    dropped = {
        (name, index)
        for name, same in functions.items()
        if len(same) == 1
        for index, parameter in enumerate(same[0].parameters)
        if held_type(parameter.param_type)
    }
    calls = {name: _calls_and_reads(same) for name, same in functions.items()}
    changed = True
    while changed:
        # A parameter that a kept one receives, or that the body reads, is kept too.
        kept = {
            (name, index)
            for name, index in dropped
            if functions[name][0].parameters[index].name
            in _read_names(calls[name], dropped)
        }
        dropped -= kept
        changed = bool(kept)
    for found, _names in calls.values():
        for call in found:
            _remove_at(
                call.arguments,
                {i for n, i in dropped if n == call_name(call)},
            )
    for name, (function, *_others) in functions.items():
        _remove_at(function.parameters, {i for n, i in dropped if n == name})


def _remove_at(items, indices):
    # The list is shared with the alias attributes of its node.
    items[:] = [item for index, item in enumerate(items) if index not in indices]


def _calls_and_reads(functions):
    """The calls and the identifiers of the bodies of ``functions``."""
    calls = []
    names = []
    stack = [f.body for f in functions if isinstance(f.body, A.ASTNode)]
    while stack:
        node = stack.pop()
        if isinstance(node, A.FunctionCallNode):
            calls.append(node)
        elif isinstance(node, A.IdentifierNode):
            names.append(node)
        stack.extend(get_child(node, *slot) for slot in child_slot_list(node))
    return calls, names


def _read_names(body, dropped):
    """The names a body reads other than as the argument of a dropped parameter."""
    calls, names = body
    passed = {
        id(argument)
        for call in calls
        for index, argument in enumerate(call.arguments)
        if (call_name(call), index) in dropped
    }
    return {node.name for node in names if id(node) not in passed}
