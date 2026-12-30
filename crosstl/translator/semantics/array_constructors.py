"""The element type in the name of an array constructor.

CrossGL builds an array value with a call of its type, ``i16vec3[2](a, b)``. The parser reads the callee as a subscripted
name, while the text that passes add holds the whole spelling in one name. A pass that replaces an element type has to
replace it in both.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["ArrayConstructor", "array_constructor"]


class ArrayConstructor:
    """A call that builds an array: the name of its elements and the count of its dimensions."""

    def __init__(self, callee, element, dimensions):
        self.callee = callee
        self.element = element
        self.dimensions = dimensions

    def rename(self, element):
        self.callee.name = self.callee.name.replace(self.element, element, 1)
        self.element = element


def array_constructor(call):
    """The :class:`ArrayConstructor` of a call whose callee is a subscripted name, else ``None``.

    The name can also be that of a table of functions, so the caller checks that it is a type.
    """
    callee, dimensions = getattr(call, "function", None), 0
    while isinstance(callee, A.ArrayAccessNode):
        callee, dimensions = callee.array_expr, dimensions + 1
    if not isinstance(callee, A.IdentifierNode):
        return None
    element, _, sizes = str(callee.name).partition("[")
    if sizes:
        dimensions += 1 + sizes.count("[")
    return ArrayConstructor(callee, element.strip(), dimensions) if dimensions else None
