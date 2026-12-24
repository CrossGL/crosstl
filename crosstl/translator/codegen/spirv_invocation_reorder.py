"""SPIR-V lowering of HLSL shader execution reordering: ``dx::MaybeReorderThread(hint, bits)``.

``OpReorderThreadWithHintEXT Hint Bits`` (``SPV_EXT_shader_invocation_reorder``, capability
``ShaderInvocationReorderEXT``) regroups the invocations of a ray generation shader around the low ``Bits`` bits of
``Hint``, the operation of the HLSL Shader Model 6.9 intrinsic; glslang emits it for ``reorderThreadEXT(hint, bits)``.
Both operands are 32-bit integers. :mod:`..semantics.shader_execution_reordering` refuses the other overloads and
stages first.
"""

from __future__ import annotations

__all__ = ["spirv_invocation_reorder_call"]


def spirv_invocation_reorder_call(codegen, arguments):
    """Emit ``OpReorderThreadWithHintEXT``; the call has no value."""
    hint, bits = (
        codegen.ray_tracing_uint_operand(argument, "ReorderThread", role)
        for argument, role in zip(arguments, ("hint", "hint bit count"))
    )
    if hint is None or bits is None:
        return None
    codegen.require_capability("ShaderInvocationReorderEXT")
    codegen.require_extension("SPV_EXT_shader_invocation_reorder")
    codegen.emit(f"OpReorderThreadWithHintEXT %{hint.id} %{bits.id}")
    return None
