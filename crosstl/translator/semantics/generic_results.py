"""The value type of a call of a generic function: ``uint2`` for ``h(uint2(1, 2))`` where ``h`` returns its ``T``.

The generators make the instances of most generic functions themselves, so a pass meets calls whose declared result
is only ``T``. Without the type a pass can't tell that ``dot(h(a), b)`` multiplies integers, for example.
"""

from __future__ import annotations

from .. import ast as A
from .generic_specificity import type_parameter_names
from .hub_types import element_type_node, type_from_name, type_from_node

__all__ = ["generic_result"]


def generic_result(scope, functions, name, expr):
    """The type of ``expr``, a call of one of the generic ``functions``, or ``None`` when its arguments leave it open."""
    arguments = expr.arguments or []
    fitting = [f for f in functions if len(f.parameters or ()) == len(arguments)]
    if len(fitting) != 1:
        return None
    (function,) = fitting
    returned, lanes = function.return_type, None
    if isinstance(returned, A.VectorType):
        returned, lanes = returned.element_type, returned.size
    parameters = type_parameter_names(function)
    wanted = getattr(returned, "name", None)
    if wanted not in parameters:
        return type_from_node(function.return_type)
    bound = _explicit(name, expr, parameters.index(wanted))
    if bound is None:
        pairs = [
            (item.param_type, argument)
            for item, argument in zip(function.parameters, arguments)
        ]
        # A literal takes the type that another argument gives the parameter.
        pairs.sort(key=lambda pair: isinstance(pair[1], A.LiteralNode))
        found = (_bound(scope, wanted, *pair) for pair in pairs)
        bound = next((value for value in found if value is not None), None)
    if bound is None or lanes is None:
        return bound
    return bound.with_lanes(lanes) if bound.lanes == 1 else None


def _explicit(name, expr, index):
    """The type argument at ``index`` that the call itself names, as ``h<uint2>(a)`` does."""
    # The parser keeps the arguments in the name of the callee, or beside it.
    written = list(getattr(expr, "generic_args", None) or [])
    _, bracket, text = name.partition("<")
    if bracket:
        from .narrow_generic_calls import explicit_call_parts

        written = explicit_call_parts(expr)[1]
    if index >= len(written):
        return None
    argument = written[index]
    return type_from_name(argument.strip()) if text else type_from_node(argument)


def _bound(scope, wanted, declared, argument):
    """The type that ``argument`` gives the type parameter ``wanted`` of its parameter's type ``declared``."""
    if isinstance(declared, A.ReferenceType):
        declared = declared.referenced_type
    if getattr(declared, "name", None) == wanted:
        return scope.infer(argument)
    if isinstance(declared, A.VectorType):
        value = scope.infer(argument)
        if getattr(declared.element_type, "name", None) != wanted or value is None:
            return None
        return value.scalar if value.lanes > 1 else None
    given = scope.node_type(argument)
    if isinstance(declared, A.ArrayType):
        while isinstance(declared, A.ArrayType) and given is not None:
            declared, given = declared.element_type, element_type_node(given)
        named = getattr(declared, "name", None) == wanted
        return type_from_node(given) if named and given is not None else None
    if given is None and isinstance(argument, A.FunctionCallNode):
        given = scope.functions.get(str(getattr(argument.function, "name", "")))
    if getattr(given, "name", None) != getattr(declared, "name", None):
        return None
    # ``Pair<T>`` and ``Pair<uint2>``
    named = getattr(declared, "generic_args", None) or ()
    held = getattr(given, "generic_args", None) or ()
    for parameter, value in zip(named, held):
        if getattr(parameter, "name", None) == wanted and isinstance(value, A.TypeNode):
            return type_from_node(value)
    return None
