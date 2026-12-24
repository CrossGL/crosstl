"""HLSL's ``[WaveSize(N)]`` in SPIR-V output.

SPIR-V has no execution mode for a required subgroup size: Vulkan sets it when it creates the pipeline, through
``VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`` (VK_EXT_subgroup_size_control, core in Vulkan 1.3). The
module therefore checks the size it runs with. The entry point compares the ``SubgroupSize`` built-in with the
declared size before its first statement and returns when they differ, as GLSL output does with
``gl_SubgroupSize``. A host must still request the size when it creates the pipeline.
"""

from __future__ import annotations

from ..refusals import VulkanRefusal
from .spirv_values import SpirvId, SpirvType

__all__ = [
    "WAVE_SIZE_ATTRIBUTE_NAMES",
    "emit_required_subgroup_size_guard",
    "required_subgroup_size",
]

WAVE_SIZE_ATTRIBUTE_NAMES = frozenset({"wavesize", "hlsl_wavesize"})

# Vulkan's subgroup sizes are powers of two from 1 through 128.
_SUBGROUP_SIZES = frozenset({1, 2, 4, 8, 16, 32, 64, 128})


def required_subgroup_size(codegen, function_node, is_compute_entry):
    """The subgroup size a compute entry's ``WaveSize`` requires, or ``None`` without the attribute."""
    attributes = [
        attribute
        for attribute in getattr(function_node, "attributes", None) or ()
        if codegen.normalized_metadata_name(getattr(attribute, "name", ""))
        in WAVE_SIZE_ATTRIBUTE_NAMES
    ]
    if not attributes:
        return None
    if not is_compute_entry:
        raise VulkanRefusal(
            "SPIR-V WaveSize attribute is only valid on compute shader entry points"
        )
    if len(attributes) != 1:
        raise VulkanRefusal("SPIR-V WaveSize attribute must appear at most once")
    arguments = getattr(attributes[0], "arguments", None) or []
    if len(arguments) != 1:
        raise VulkanRefusal(
            "SPIR-V WaveSize attribute requires exactly one subgroup size; "
            "a range of wave sizes has no SPIR-V lowering"
        )
    size = codegen.literal_int_argument(arguments[0])
    if size not in _SUBGROUP_SIZES:
        raise VulkanRefusal(
            "SPIR-V WaveSize attribute must be an integer literal that is a power of "
            "two from 1 through 128"
        )
    return size


def emit_required_subgroup_size_guard(codegen, size):
    """Return from the entry point being generated unless it runs with subgroups of ``size`` invocations."""
    if size is None:
        return
    actual = codegen.get_variable_value(
        codegen.ensure_compute_builtin("gl_SubgroupSize")
    )
    uint_type = codegen.register_primitive_type("uint")
    mismatch = codegen.binary_operation(
        "!=", uint_type, actual, codegen.register_constant(size, uint_type)
    )
    return_label = SpirvId(codegen.get_id(), SpirvType("label"))
    body_label = SpirvId(codegen.get_id(), SpirvType("label"))
    codegen.create_selection_merge(body_label)
    codegen.create_conditional_branch(mismatch, return_label, body_label)
    codegen.emit(f"%{return_label.id} = OpLabel")
    codegen.current_label = return_label.id
    codegen.create_return()
    codegen.emit(f"%{body_label.id} = OpLabel")
    codegen.current_label = body_label.id
