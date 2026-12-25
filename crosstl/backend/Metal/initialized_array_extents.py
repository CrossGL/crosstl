"""The element count a Metal array of unknown bound takes from its initializer.

``constant Sample kernel[] = {{1, 2}, {3, 4}};`` declares an array of two elements (C++14 [dcl.init.aggr]/4), and
``sizeof(kernel)`` is the size of those two. The count is the number of initializer clauses where every clause
initializes one element: the clauses are braced lists, or the element is a scalar. Other lists may leave out the
braces around an element ([dcl.init.aggr]/12), and designators name positions, so their type is kept as written.
"""

from __future__ import annotations

import re

from ..common_ast import InitializerListNode
from .array_designators import has_array_designators

__all__ = ["array_type_with_initialized_extent", "declarator_array_parts"]

_DECLARATOR_ARRAY = re.compile(r"([^\[\]]+)\[([^\[\]]+)\]((?:\[[^\[\]]*\])*)")
_UNKNOWN_BOUND = re.compile(r"([^\[\]]+)\[\s*\]((?:\[[^\[\]]*\])*)")


def array_type_with_initialized_extent(codegen, metal_type, initializer):
    """``metal_type`` (``T[]`` or ``T[][N]``) with the bound that ``initializer`` gives it, or unchanged."""
    match = _UNKNOWN_BOUND.fullmatch(str(metal_type or "").strip())
    if match is None or not isinstance(initializer, InitializerListNode):
        return metal_type
    clauses = initializer.elements
    if not clauses or has_array_designators(initializer):
        return metal_type
    element, inner = match.groups()
    braced = all(isinstance(clause, InitializerListNode) for clause in clauses)
    if not braced and (
        inner
        or codegen.metal_scalar_arithmetic_type_info(
            codegen.resolve_type_alias(element.strip())
        )
        is None
    ):
        return metal_type
    return f"{element}[{len(clauses)}]{inner}"


def declarator_array_parts(metal_type):
    """``("T[M]", "N")`` for ``T[N][M]``, the element type and extent of a C array, or ``None``."""
    match = _DECLARATOR_ARRAY.fullmatch(str(metal_type or "").strip())
    if match is None:
        return None
    element, extent, inner = match.groups()
    return f"{element.strip()}{inner}", extent.strip()
