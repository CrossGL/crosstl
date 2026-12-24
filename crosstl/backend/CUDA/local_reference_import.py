"""Local references of CUDA and HIP functions.

``float& r = values[i];`` gives ``values[i]`` another name (C++17 [dcl.ref]). CrossGL writes the same declaration,
``var r: f32& = values[i];``, and the translator replaces ``r`` by the object where the target has no references. The
converters wrote a variable of the referenced type, so writes through ``r`` were lost.

A ``const T&`` or ``T&&`` may instead bind the value of an expression ([dcl.init.ref]), which then lives as long as the
reference, so it imports as a variable that holds the value.
"""

from __future__ import annotations

from ..common_ast import ArrayAccessNode, MemberAccessNode, UnaryOpNode, VariableNode
from .reference_parameters import reference_kind

__all__ = ["local_variable_type"]


def _names_an_object(value):
    return (
        isinstance(value, (str, ArrayAccessNode, MemberAccessNode))
        or type(value) is VariableNode
        or (isinstance(value, UnaryOpNode) and value.op == "*")
    )


def local_variable_type(declared_type, resolve_alias, crossgl_type, value):
    """The CrossGL type of a local ``declared_type`` variable that converts to ``crossgl_type`` without its ``&``."""
    kind = reference_kind(declared_type) or reference_kind(resolve_alias(declared_type))
    if kind is None or value is None:
        return crossgl_type
    if kind in ("const", "rvalue") and not _names_an_object(value):
        return crossgl_type
    return f"{crossgl_type}&"
