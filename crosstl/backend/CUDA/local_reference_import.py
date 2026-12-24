"""Local references of CUDA and HIP functions.

``float& r = values[i];`` gives ``values[i]`` another name (C++17 [dcl.ref]). CrossGL writes the same declaration,
``var r: f32& = values[i];``, and the translator replaces ``r`` by the object where the target has no references. The
converters wrote a variable of the referenced type, so writes through ``r`` were lost.

A ``const T&`` or ``T&&`` may instead bind the value of an expression ([dcl.init.ref]), which then lives as long as the
reference, so it imports as a variable that holds the value.
"""

from __future__ import annotations

from ..common_ast import (
    ArrayAccessNode,
    CastNode,
    MemberAccessNode,
    UnaryOpNode,
    VariableNode,
)
from .reference_parameters import reference_kind

__all__ = ["local_variable_type", "referenced_object"]


def referenced_object(declared_type, resolve_alias, value):
    """``value`` without the casts to a reference of its own type that a local reference may be bound through.

    ``T&& r = static_cast<T&&>(x);`` binds ``r`` to ``x`` itself ([expr.static.cast]).
    """
    record = _referenced_type(declared_type, resolve_alias)
    while (
        record is not None
        and isinstance(value, CastNode)
        and _referenced_type(value.target_type, resolve_alias) == record
    ):
        value = value.expression
    return value


def _referenced_type(type_text, resolve_alias):
    for text in (str(type_text), str(resolve_alias(type_text))):
        if reference_kind(text) is not None:
            words = text.replace("&", " ").split()
            name = " ".join(word for word in words if word not in ("const", "struct"))
            return str(resolve_alias(name))
    return None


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
