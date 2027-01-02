"""Constants that decide whether a stage structure has a member: ``float d [[depth(any), function_constant(HAS_DEPTH)]]``.

Metal compiles a member that is an input or an output of a stage only where its function constant is true (MSL
specification, section 5.8.1.4), and the attribute names a constant declared before the structure. The constants with a
number come first in Metal output. One that is computed from them, ``constant bool HAS_DEPTH = CLAMPS || FLOORS;``,
follows the structures as every other variable of the program: :func:`member_condition_constants` finds those that have
to come earlier.
"""

from __future__ import annotations

from ..ast import IdentifierNode

__all__ = ["member_condition_constants"]

_ATTRIBUTE = "function_constant"


def _names(node):
    return {found.name for found in node.walk() if isinstance(found, IdentifierNode)}


def member_condition_constants(structs, global_variables):
    """The variables that the conditions of members of ``structs`` read, with those that they are computed from."""
    wanted = set()
    for struct in structs or []:
        for member in getattr(struct, "members", None) or []:
            for attribute in getattr(member, "attributes", None) or []:
                if str(attribute.name).lower() == _ATTRIBUTE:
                    for argument in attribute.arguments or []:
                        wanted |= _names(argument)
    if not wanted:
        return []
    found = []
    for variable in reversed(global_variables or []):
        if getattr(variable, "name", None) in wanted:
            found.append(variable)
            value = getattr(variable, "initial_value", None)
            if value is not None:
                wanted |= _names(value)
    return found[::-1]
