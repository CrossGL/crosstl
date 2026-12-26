"""Buffers of ``void`` that no pointer view reads.

A Metal kernel template declares ``device const T* weight``, and an instance that takes no weight has ``T = void``. The
buffer keeps its binding, which the host still counts, but only the languages with pointers declare memory without a
type. :func:`declare_untyped_buffers` gives it 32-bit words in the others. The buffers that the program does read hold
words already then (:mod:`.memory_pointers`).
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .scoped_walk import program_stages

__all__ = ["declare_untyped_buffers"]

# These declare ``void*``.
_POINTER_TARGETS = frozenset({"cgl", "crossgl", "cuda", "hip", "metal", "opencl"})
_BUFFERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})
_MEMORIES = frozenset({"constant", "device"})


def _declare(node, field):
    declared = getattr(node, field, None)
    if isinstance(declared, A.NamedType) and declared.name in _BUFFERS:
        elements = declared.generic_args or []
        if [getattr(element, "name", None) for element in elements] == ["void"]:
            setattr(node, field, A.NamedType(declared.name, [A.PrimitiveType("uint")]))
    elif (
        isinstance(declared, A.PointerType)
        and getattr(declared.pointee_type, "name", None) == "void"
        and declared.address_space in _MEMORIES
    ):
        declared.pointee_type = A.PrimitiveType("uint")


def declare_untyped_buffers(program, target) -> None:
    """Declare the structured buffers of ``void`` that ``program`` binds, and the helper parameters that take them, as ``uint``."""
    if str(target or "").lower() in _POINTER_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    for declaration in getattr(program, "global_variables", None) or []:
        _declare(declaration, "var_type")
    for stage in program_stages(program):
        for declaration in getattr(stage, "local_variables", None) or []:
            _declare(declaration, "var_type")
    for function in iter_functions(program):
        for parameter in function.parameters or []:
            _declare(parameter, "param_type")
