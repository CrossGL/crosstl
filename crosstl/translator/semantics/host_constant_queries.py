"""``is_function_constant_defined(name)``: whether the host set a specialization constant.

MSL 3.2 section 5.8.1 has the function for the constants that ``[[function_constant(n)]]`` declares, and Metal output
writes it as it is. :mod:`.host_constant_types` gives the other targets a second constant for the answer.
"""

from __future__ import annotations

from .binding_constants import SPECIALIZATION_INDEX_ATTRIBUTES

__all__ = ["DEFINED_QUERY", "asks_about_a_host_constant", "supplied_constants"]

DEFINED_QUERY = "is_function_constant_defined"


def supplied_constants(program) -> list:
    """The constants of ``program`` that have a specialization id."""
    declared = [
        *(getattr(program, "global_variables", None) or []),
        *(getattr(program, "constants", None) or []),
    ]
    return [
        node
        for node in declared
        if isinstance(getattr(node, "name", None), str)
        and any(
            str(attribute.name).lower() in SPECIALIZATION_INDEX_ATTRIBUTES
            for attribute in getattr(node, "attributes", None) or []
        )
    ]


def asks_about_a_host_constant(program, call) -> bool:
    """Whether ``call`` asks about a constant of ``program``, also one that a project has given its value."""
    arguments = getattr(call, "arguments", None) or []
    name = getattr(arguments[0], "name", None) if len(arguments) == 1 else None
    if name is None:
        return False
    return any(
        node.name == name
        for node in [*supplied_constants(program), *(program.constants or [])]
    )
