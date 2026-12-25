"""Entry point arguments that are only there when a function constant is set.

``const device float* bias [[buffer(2), function_constant(use_bias)]]`` in MSL (3.2 section 5.8.1) is an argument that
the host binds only where ``use_bias`` is true. The other targets declare every resource, bound or not, and a shader
does not read this one while the constant is false. There :func:`drop_argument_conditions` removes the condition: on a
module variable, which an argument may become, the attribute would be the number of a specialization constant.
:func:`argument_condition` still names the constant of such a parameter.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["argument_condition", "drop_argument_conditions"]

_ATTRIBUTE = "function_constant"
_ANNOTATION = "argument_condition"


def argument_condition(parameter) -> str | None:
    """The name of the constant that ``parameter`` is only there with, also after the condition was removed."""
    for attribute in getattr(parameter, "attributes", None) or []:
        arguments = getattr(attribute, "arguments", None) or []
        if str(attribute.name).lower() == _ATTRIBUTE and len(arguments) == 1:
            return getattr(arguments[0], "name", None)
    return (getattr(parameter, "annotations", None) or {}).get(_ANNOTATION)


def drop_argument_conditions(program, target) -> int:
    """Remove the conditions of the parameters in ``program`` unless ``target`` is Metal; returns how many it had."""
    if str(target or "").lower() == "metal" or not isinstance(program, A.ShaderNode):
        return 0
    dropped = 0
    for node in program.walk():
        for parameter in getattr(node, "parameters", None) or []:
            attributes = getattr(parameter, "attributes", None) or []
            kept = [a for a in attributes if str(a.name).lower() != _ATTRIBUTE]
            if len(kept) != len(attributes):
                dropped += len(attributes) - len(kept)
                parameter.annotations[_ANNOTATION] = argument_condition(parameter)
                parameter.attributes = kept
    return dropped
