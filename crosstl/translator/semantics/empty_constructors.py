"""``float()`` and ``T()``: the value zero of a scalar or vector type ([dcl.init.general]p8).

C++, WGSL and Rust write a zero so, and a template does for a type that it does not know. HLSL and GLSL have no
constructor without arguments for these types, and the other generators read the type of the value from its argument.
:func:`fill_empty_constructors` writes the argument, ``float(0.0)``. The generators instantiate a generic function
when they write it, so :func:`.typed_template_calls.instantiate_typed_calls` makes the instances of one that calls its
own parameter (:func:`constructs_parameter`) before. For Rust, whose generic functions cannot convert to their
parameter, it does so for ``T(x)`` as well.

The zero of a structure is :mod:`.zero_structures`' subject.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, type_from_name
from .rewrite import iter_subtree_nodes

__all__ = ["constructs_parameter", "fill_empty_constructors"]

# CrossGL output keeps the program as written.
_CARRYING = frozenset({"cgl", "crossgl", ""})


def _empty_calls(root):
    for node in iter_subtree_nodes(root):
        if isinstance(node, A.FunctionCallNode) and not node.arguments:
            yield node


def constructs_parameter(function, target=None) -> bool:
    """Whether the generic ``function`` holds ``T()`` for one of its type parameters, or ``T(x)`` for Rust."""
    names = {parameter.name for parameter in function.generic_params or []}
    return bool(names) and any(
        isinstance(node, A.FunctionCallNode)
        and (target == "rust" or not node.arguments)
        and call_name(node) in names
        for node in iter_subtree_nodes(function.body)
    )


def fill_empty_constructors(program, target) -> int:
    """Give ``float()`` and the like the argument zero in ``program``; returns how many it rewrote."""
    if str(target or "").lower() in _CARRYING or not isinstance(program, A.ShaderNode):
        return 0
    filled = 0
    for node in list(_empty_calls(program)):
        kind = type_from_name(call_name(node))
        if kind is None:
            continue
        name, zero = {
            "f": ("float", 0.0),
            "b": ("bool", False),
            "u": ("uint", 0),
        }.get(kind.kind, ("int", 0))
        node.arguments = node.args = [A.LiteralNode(zero, A.PrimitiveType(name))]
        filled += 1
    return filled
