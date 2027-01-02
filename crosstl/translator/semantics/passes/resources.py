"""Samplers, textures and other resources, and the operations on them that a target refuses."""

from __future__ import annotations

from ..array_length import fold_array_lengths
from ..colour_attachment_inputs import lower_colour_attachment_inputs
from ..constant_buffer_size import refuse_large_constant_buffers
from ..constant_buffers import declare_uniform_constant_buffers
from ..debug_printf import (
    DEBUG_PRINTF_FUNCTIONS,
    refuse_debug_printf,
    refuse_debug_printf_values,
)
from ..descriptor_arrays import flatten_descriptor_arrays
from ..feedback_textures import FEEDBACK_TEXTURE_TYPES, refuse_feedback_textures
from ..fixed_sampler_reads import write_fixed_sampler_reads
from ..fixed_samplers import bind_fixed_samplers
from ..glsl_es_block_arrays import select_block_array_elements
from ..hlsl_ray_payloads import annotate_hlsl_ray_payloads
from ..hlsl_stage_interfaces import legalize_hlsl_stage_interfaces
from ..image_parameter_formats import format_image_parameters, infer_surface_assignments
from ..imageblocks import refuse_imageblocks
from ..implicit_lod import legalize_implicit_lod
from ..lod_queries import write_lod_queries
from ..multisample_offsets import add_multisample_offsets
from ..multisampled_images import read_multisampled_images
from ..offset_gathers import legalize_offset_gathers
from ..opaque_structs import legalize_opaque_struct_members
from ..opengl_nonuniform_elements import select_nonuniform_elements
from ..program_words import TEXTURE_WORDS
from ..quad_comparisons import place_quad_comparisons
from ..raw_gathers import RAW_GATHERS, write_raw_gathers
from ..register_spaces import bind_combined_register_arrays, settle_register_spaces
from ..runtime_array_lengths import declare_runtime_array_lengths
from ..sampler_states import legalize_sampler_states
from ..shader_records import refuse_shader_record_buffers
from ..shadow_samples import legalize_shadow_samples
from ..specialization_sized_tails import open_specialization_sized_tails
from ..texel_offset_forms import write_texel_offset_forms
from ..texel_offsets import legalize_texel_offsets
from ..texture_float_operands import convert_texture_operands
from ..texture_lod_clamp import refuse_texture_lod_clamp
from ..texture_operands import check_texture_operands
from ..texture_residency import declare_hlsl_residency_status, refuse_texture_residency
from ..webgl_gathers import lower_webgl_gathers
from ..webgl_sampler_arrays import select_sampler_array_elements
from ..webgl_unsized_arrays import size_webgl_texture_arrays
from ..wgsl_resource_arrays import lower_resource_arrays
from ..writable_buffer_arguments import copy_readers_of_writable_buffers

__all__ = ["run"]


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    if report.may_use_part("sampler"):
        write_fixed_sampler_reads(program, report.target)
        bind_fixed_samplers(program, report.target)
    if report.may_use_part("imageblock", "pixel_format"):
        refuse_imageblocks(program, report.target, entry_point)
    lower_colour_attachment_inputs(program, report.target)
    if report.source == "directx":
        bind_combined_register_arrays(program, report.target)
    settle_register_spaces(program, report.target)
    if report.may_use_part("sampler"):
        legalize_sampler_states(program, report.target)
    refuse_shader_record_buffers(program, report.target)
    if report.may_use(DEBUG_PRINTF_FUNCTIONS):
        refuse_debug_printf(program, report.target)
        refuse_debug_printf_values(program, report.source, report.target)
    if report.may_use(RAW_GATHERS):
        write_raw_gathers(program, report.target)
    textures = report.may_use_part(*TEXTURE_WORDS)
    if textures:
        read_multisampled_images(program, report.target)
        write_texel_offset_forms(program, report.target)
        convert_texture_operands(program, report.target)
        check_texture_operands(program, report.target)
        add_multisample_offsets(program, report.target)
        refuse_texture_lod_clamp(program, report.target)
        refuse_texture_residency(program, report.target)
    if report.may_use(FEEDBACK_TEXTURE_TYPES):
        refuse_feedback_textures(program, report.target)
    declare_hlsl_residency_status(program, report.target)
    fold_array_lengths(program, report.target)
    open_specialization_sized_tails(program, report.target)
    declare_runtime_array_lengths(program, report.target)
    refuse_large_constant_buffers(program, report.target)
    declare_uniform_constant_buffers(program, report.target)
    legalize_hlsl_stage_interfaces(program, report.target)
    annotate_hlsl_ray_payloads(program, report.target)
    legalize_opaque_struct_members(program, report.target)
    flatten_descriptor_arrays(program, report.target)
    if report.source in {"cgl", "crossgl"} and report.may_use({"imageLoad"}):
        infer_surface_assignments(program, report.target)
    format_image_parameters(program, report.target)
    if textures:
        legalize_shadow_samples(program, report.target)
        if place_quad_comparisons(program, report.target):
            report.add_names({"gl_FragCoord"})
        if legalize_offset_gathers(program, report.target):
            legalize_texel_offsets(program, report.target)
    # The stage check also rejects derivatives, even without a single texture.
    if textures or report.may_use_part(
        "dfdx", "dfdy", "ddx", "ddy", "dpdx", "dpdy", "fwidth"
    ):
        legalize_implicit_lod(program, report.target)
    if textures:
        lower_webgl_gathers(program, report.target)
    size_webgl_texture_arrays(program, report.target)
    select_sampler_array_elements(program, report.target)
    select_nonuniform_elements(program, report.target)
    select_block_array_elements(program, report.target)
    if textures:
        write_lod_queries(program, report.target)
    lower_resource_arrays(program, report.target)
    copy_readers_of_writable_buffers(program, report.target)
