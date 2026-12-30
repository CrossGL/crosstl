"""HLSL's ``TextureBuffer<T>``, a ``T`` that a shader reads through a texture register.

Direct3D packs its members as it packs those of a ``ConstantBuffer<T>`` and binds a read-only view in place of a
constant buffer. No other target has such a type, and their output declared a ``TextureBuffer<Light>`` that no compiler
knows. :func:`read_texture_buffers` makes it a ``ConstantBuffer<T>``, as a ``tbuffer`` block is a ``cbuffer`` marked
``@ tbuffer``.
"""

from __future__ import annotations

from copy import copy

from .. import ast as A
from .hub_types import iter_functions

__all__ = ["is_texture_buffer", "read_texture_buffers"]

_ATTRIBUTE = "tbuffer"
_HLSL_TARGETS = frozenset({"directx", "hlsl"})


def is_texture_buffer(node) -> bool:
    """Whether ``node`` declares a ``tbuffer`` or was a ``TextureBuffer<T>``."""
    return any(
        str(getattr(attribute, "name", "")).lower() == _ATTRIBUTE
        for attribute in getattr(node, "attributes", None) or []
    )


def _constant_buffer(kind):
    """``kind`` with its ``TextureBuffer<T>`` as a ``ConstantBuffer<T>``, or ``None`` where it holds none."""
    if isinstance(kind, A.ArrayType):
        element = _constant_buffer(kind.element_type)
        if element is None:
            return None
        kind = copy(kind)
        kind.element_type = element
        return kind
    if not isinstance(kind, A.NamedType) or kind.name != "TextureBuffer":
        return None
    if len(kind.generic_args or []) != 1:
        return None
    return A.NamedType("ConstantBuffer", list(kind.generic_args))


def read_texture_buffers(program, target) -> int:
    """Declare the texture buffers of ``program`` as constant buffers for a target without them; returns how many."""
    if str(target or "").lower() in _HLSL_TARGETS:
        return 0
    if not isinstance(program, A.ShaderNode):
        return 0
    stages = (program.stages or {}).values()
    changed = 0
    for variables in (
        program.global_variables,
        *(getattr(stage, "local_variables", None) for stage in stages),
    ):
        for variable in variables or []:
            kind = _constant_buffer(getattr(variable, "var_type", None))
            if kind is not None:
                variable.var_type = variable.vtype = kind
                variable.attributes = [
                    A.AttributeNode(_ATTRIBUTE, []),
                    *(variable.attributes or []),
                ]
                changed += 1
    for function in iter_functions(program):
        for parameter in function.parameters or []:
            kind = _constant_buffer(parameter.param_type)
            if kind is not None:
                parameter.param_type = kind
                changed += 1
    return changed
