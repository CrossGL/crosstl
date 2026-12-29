"""Vulkan's module requirements in HLSL sources, for targets that are not SPIR-V.

``[[vk::ext_extension("SPV_...")]]`` and ``[[vk::ext_capability(N)]]`` name an extension and a capability that the
SPIR-V module of a function must declare. They change nothing that the function computes, and no other target has a
place for them: HLSL, GLSL and Metal output read them as the semantic of the function and refused it. SPIR-V output
declares them (:mod:`..codegen.spirv_inline_requirements`).

``vk::ext_execution_mode(4462, 32)`` states how the SPIR-V module computes, here that it rounds to the nearest even
number. Several targets wrote the call as it stood. It is refused.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.spirv_inline_requirements import INLINE_REQUIREMENT_ATTRIBUTES
from ..diagnostics import CODE_PREFIX
from ..refusals import TargetRefusal
from .hub_types import call_name, iter_functions
from .scoped_walk import ScopedWalker

__all__ = [
    "EXECUTION_MODES",
    "ExecutionModeUnsupportedError",
    "drop_module_requirements",
    "refuse_execution_modes",
]

_KEEPING = frozenset({"cgl", "crossgl", "", "vulkan", "spirv"})
EXECUTION_MODES = frozenset({"vk::ext_execution_mode", "vk::ext_execution_mode_id"})


class ExecutionModeUnsupportedError(TargetRefusal):
    """An execution mode of SPIR-V in the source, for a target that has none."""

    code = f"{CODE_PREFIX}execution-mode-unsupported"
    missing_capabilities = ("spirv.execution-modes",)


def drop_module_requirements(program, target):
    if target in _KEEPING:
        return
    for function in iter_functions(program):
        attributes = getattr(function, "attributes", None)
        if attributes:
            attributes[:] = [
                attribute
                for attribute in attributes
                if attribute.name not in INLINE_REQUIREMENT_ATTRIBUTES
            ]


def refuse_execution_modes(program, target):
    # HLSL output is HLSL for Vulkan too, where DXC reads the call.
    if target not in _KEEPING | {"directx", "hlsl"}:
        _ExecutionModes(program, target).run_program()


class _ExecutionModes(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target

    def visit(self, node):
        if isinstance(node, A.FunctionCallNode) and call_name(node) in EXECUTION_MODES:
            raise ExecutionModeUnsupportedError(
                f"{call_name(node)} sets an execution mode of a SPIR-V module, which {self.target} does not have",
                span=getattr(node, "source_location", None),
            )
