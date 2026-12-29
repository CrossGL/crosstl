"""Variables and parameters declared ``@packed``: MSL's packed vectors outside structures and buffers.

``vec3[2] v @packed`` is Metal's ``packed_float3 v[2]``, six ``float`` without gaps. Only a pointer of another type
into the variable sees the difference, and only Metal and CrossGL write the mark. For the other targets this pass
moves it to the type, where :mod:`.memory_views` reads it.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.buffer_member_layout import member_is_packed
from .hub_types import iter_functions
from .rewrite import child_values

__all__ = ["is_packed_type", "note_packed_locals", "packed_type"]

_KEEPS_MARK = frozenset({"", "cgl", "crossgl", "metal"})
_INNER = ("element_type", "pointee_type", "referenced_type")


def is_packed_type(node) -> bool:
    """Whether the vectors of the type ``node`` are packed."""
    return getattr(node, "packed_vectors", False)


def packed_type(node):
    """A copy of the type ``node`` whose vectors are packed."""
    copied = kind = copy.deepcopy(node)
    while kind is not None:
        kind.packed_vectors = True
        kind = next(
            (getattr(kind, name) for name in _INNER if hasattr(kind, name)), None
        )
    return copied


def note_packed_locals(program, target) -> None:
    """Mark the types of the variables and parameters that functions declare ``@packed``."""
    if str(target or "").lower() in _KEEPS_MARK:
        return
    for function in iter_functions(program):
        for parameter in function.parameters or []:
            _note(parameter, "param_type")
        pending = [function.body]
        while pending:
            node = pending.pop()
            if isinstance(node, A.VariableNode):
                _note(node, "var_type")
            pending.extend(child_values(node))


def _note(declaration, field):
    if not member_is_packed(declaration):
        return
    declaration.attributes = [
        attribute
        for attribute in declaration.attributes
        if str(attribute.name).lower() != "packed"
    ]
    setattr(declaration, field, packed_type(getattr(declaration, field)))
