"""Entry point arguments that are only there when a function constant is set.

``const device float* bias [[buffer(2), function_constant(use_bias)]]`` in MSL (3.2 section 5.8.1) is an argument that
the host binds only where ``use_bias`` is true. The other targets declare every resource, bound or not, and a shader
does not read this one while the constant is false. There :func:`drop_argument_conditions` removes the condition: on a
module variable, which an argument may become, the attribute would be the number of a specialization constant.
:func:`argument_condition` still names the constant of such a parameter. The entry point keeps the names of its
conditions (:func:`argument_condition_names`): the program still declares these constants, because its host gives each
of them a value.
"""

from __future__ import annotations

from .. import ast as A

__all__ = [
    "argument_condition",
    "argument_condition_names",
    "drop_argument_conditions",
    "keep_argument_condition",
    "never_together",
]

_ATTRIBUTE = "function_constant"
_PARAMETER_ANNOTATION = "argument_condition"
_FUNCTION_ANNOTATION = "argument_conditions"


def argument_condition(parameter) -> str | None:
    """The name of the constant that ``parameter`` is only there with, also after the condition was removed."""
    for attribute in getattr(parameter, "attributes", None) or []:
        arguments = getattr(attribute, "arguments", None) or []
        if str(attribute.name).lower() == _ATTRIBUTE and len(arguments) == 1:
            return getattr(arguments[0], "name", None)
    return (getattr(parameter, "annotations", None) or {}).get(_PARAMETER_ANNOTATION)


def keep_argument_condition(parameter, declaration) -> None:
    """Record on ``declaration``, which takes the place of ``parameter``, the constant that it is only there with."""
    condition = argument_condition(parameter)
    if condition is not None:
        declaration.add_annotation(_PARAMETER_ANNOTATION, condition)


def never_together(first, second) -> bool:
    """Whether two entry arguments may name one index: each is there only with a function constant.

    A program gives such a pair constants that are never both true, as Metal asks of a pipeline.
    """
    return bool(argument_condition(first) and argument_condition(second))


def argument_condition_names(function) -> set:
    """The constants in the conditions that ``function``'s parameters had."""
    return set(
        (getattr(function, "annotations", None) or {}).get(_FUNCTION_ANNOTATION, ())
    )


def drop_argument_conditions(program, target) -> int:
    """Remove the conditions of the parameters in ``program`` unless ``target`` is Metal; returns how many it had."""
    if str(target or "").lower() == "metal" or not isinstance(program, A.ShaderNode):
        return 0
    dropped = 0
    for node in program.walk():
        for parameter in getattr(node, "parameters", None) or []:
            attributes = getattr(parameter, "attributes", None) or []
            conditions = [a for a in attributes if str(a.name).lower() == _ATTRIBUTE]
            if conditions:
                dropped += len(conditions)
                parameter.annotations[_PARAMETER_ANNOTATION] = argument_condition(
                    parameter
                )
                parameter.attributes = [a for a in attributes if a not in conditions]
                names = {
                    named.name
                    for condition in conditions
                    for argument in condition.arguments or []
                    for named in argument.walk()
                    if isinstance(named, A.IdentifierNode)
                }
                node.annotations[_FUNCTION_ANNOTATION] = (
                    argument_condition_names(node) | names
                )
    return dropped
