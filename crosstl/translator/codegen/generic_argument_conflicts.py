"""Call arguments that rule out an overload of a generic function.

``fill(uvec2 at, T[4] out)`` and ``fill(T at, T[4] out)`` both take a call with a ``uvec2`` and an ``int[4]``, but the
second one deduces ``uvec2`` from one argument and ``int`` from the other, so C++ discards it ([temp.deduct.type]/2).
A vector does not convert to a scalar or to a vector of another size either, and a list of three numbers initializes
only a vector of three. :func:`is_conflicting_argument` finds such arguments, and the overload with the fewest is
called.
"""

from __future__ import annotations

from ..ast import ArrayLiteralNode
from ..semantics.builtin_type_names import SCALAR_TYPE_NAMES
from .generic_vector_deduction import vector_element_and_size

__all__ = ["is_conflicting_argument"]


def is_conflicting_argument(argument, expected, actual, bindings, deduced, normalize):
    """Whether ``argument`` of type ``actual`` cannot be passed to a parameter of the concrete type ``expected``.

    ``bindings`` are the type arguments the call gives the function, ``deduced`` the ones this argument alone gives,
    and ``normalize`` spells a type in one way.
    """
    wanted = vector_element_and_size(normalize(expected))
    if isinstance(argument, ArrayLiteralNode):
        count = len(argument.elements)
        if wanted is not None:
            return count > wanted[1]
        return count > 1 and normalize(expected) in SCALAR_TYPE_NAMES
    if any(
        normalize(value) != normalize(bindings.get(name, value))
        for name, value in deduced.items()
    ):
        return True
    given = vector_element_and_size(normalize(actual)) if actual else None
    if given is None:
        return False
    if wanted is None:
        return normalize(expected) in SCALAR_TYPE_NAMES
    return wanted[1] != given[1]
