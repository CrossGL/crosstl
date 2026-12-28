"""Inputs of Vulkan extensions that a program declares under their own names, read by name as GLSL reads them.

A SPIR-V module declares each built-in it reads as a variable, so CrossGL written from one has
``uint gl_WarpIDNV @input @gl_WarpIDNV;`` where GLSL source only names ``gl_WarpIDNV``. Each generator writes or
refuses the name. A target without the value took the declaration for a variable of the program instead: WGSL, Metal,
CUDA, HIP and Slang output declared one that nothing writes, and the shader read zero.

:func:`read_builtin_inputs_by_name` drops these declarations, so that a generator sees the names alone.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_values import _stages

__all__ = ["read_builtin_inputs_by_name"]

# GL_NV_shader_sm_builtins and GL_EXT_device_group.
_NAMES = frozenset(
    {
        "gl_DeviceIndex",
        "gl_SMCountNV",
        "gl_SMIDNV",
        "gl_WarpIDNV",
        "gl_WarpsPerSMNV",
    }
)
# CrossGL keeps the declaration, and GLSL and SPIR-V output bind it.
_DECLARING_TARGETS = frozenset(
    {None, "", "cgl", "crossgl", "glsl", "opengl", "spirv", "vulkan"}
)


def _declares_builtin(node):
    return (
        isinstance(node, A.VariableNode)
        and node.name in _NAMES
        and any(
            getattr(attribute, "name", None) == node.name
            for attribute in node.attributes or []
        )
    )


def read_builtin_inputs_by_name(program, target) -> int:
    """Drop the declarations of the built-in inputs above from ``program``; returns how many there were."""
    if target in _DECLARING_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    count = 0
    owners = [(program, "global_variables")]
    owners += [(stage, "local_variables") for stage in _stages(program)]
    for owner, field in owners:
        variables = getattr(owner, field, None) or []
        kept = [node for node in variables if not _declares_builtin(node)]
        if len(kept) != len(variables):
            count += len(variables) - len(kept)
            setattr(owner, field, kept)
    return count
