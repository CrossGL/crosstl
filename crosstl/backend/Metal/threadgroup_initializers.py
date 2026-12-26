"""Zero initializers of threadgroup variables.

``threadgroup float sums[32] = {0};`` compiles in MSL, but the device does not apply the initializer: the memory holds
unspecified values until a thread writes it, so programs clear it themselves. No other target takes an initializer
there. :func:`without_threadgroup_zero` leaves it out. An initializer with another value stays, and the targets refuse
it: a program that relies on such a value is wrong in MSL too.
"""

from __future__ import annotations

import re

from ..common_ast import AssignmentNode, InitializerListNode, VariableNode

__all__ = ["without_threadgroup_zero"]

_ZERO = re.compile(r"0+[uUlL]*|0*\.?0*(?:[eE][+-]?\d+)?[fFhH]?|false")


def _is_zero(value) -> bool:
    if isinstance(value, InitializerListNode):
        return all(_is_zero(element) for element in value.elements)
    return isinstance(value, str) and bool(value) and _ZERO.fullmatch(value) is not None


def without_threadgroup_zero(statement):
    """The declaration alone where ``statement`` declares threadgroup memory as zero, else ``statement``."""
    if not isinstance(statement, AssignmentNode) or statement.operator != "=":
        return statement
    declared = statement.left
    if (
        not isinstance(declared, VariableNode)
        or not declared.vtype
        or "threadgroup" not in (declared.qualifiers or ())
        or str(declared.vtype).rstrip().endswith(("*", "&"))
        or not _is_zero(statement.right)
    ):
        return statement
    return declared
