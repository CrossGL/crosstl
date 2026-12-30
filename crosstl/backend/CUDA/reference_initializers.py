"""What a reference declared with parentheses or braces is bound to, ``int& r(x);`` and ``int& r{x};``."""

from __future__ import annotations

from ..common_ast import FunctionCallNode, InitializerListNode

__all__ = ["bound_object"]


def bound_object(vtype, value):
    """``value``, the initial value of a variable of the type ``vtype``, or the object in it that a reference names.

    A ``const`` or rvalue reference can also be bound to a new value that the parentheses or braces make.
    """
    words = str(vtype).replace("&", " & ").split()
    if words[-1:] != ["&"] or (
        "auto" not in words and ("const" in words or words[-2:] == ["&", "&"])
    ):
        return value
    given = ()
    if isinstance(value, FunctionCallNode):
        given = value.args
    elif isinstance(value, InitializerListNode):
        given = value.elements
    return given[0] if len(given) == 1 else value
