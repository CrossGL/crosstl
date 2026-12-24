"""Rule carrying: carry the source language's operation rules through CrossGL and discharge them per target.

``apply_rule_carrying(program, source, target)`` annotates the CrossGL AST with the rules ``source`` defines
(:mod:`.annotate`) and lowers them for ``target`` (:mod:`.lower`) as the rule table says (:mod:`.rule_table`). It
runs on every translation between parsing the CrossGL AST and target code generation. See
docs/source/adr/0001-rule-carrying.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .aggregate_equality import (
    AggregateEqualityOperandError,
    AggregateEqualityUnsupportedError,
    lower_aggregate_equality,
)
from .annotate import Annotator
from .array_length import fold_array_lengths
from .array_parameters import copy_written_array_parameters
from .array_values import ArrayConstructorUnsupportedError, hoist_array_constructors
from .atomic_forms import canonicalize_atomic_calls, hlsl_out_argument_atomics
from .binding_constants import BindingIndexUnresolvedError, fold_binding_constants
from .bit_fields import BitFieldUnsupportedError, lower_bit_fields
from .bit_functions import legalize_bit_functions
from .block_buffers import declare_blocks_as_buffers
from .block_matrix_orders import BlockMatrixOrderError, distribute_block_matrix_orders
from .bool_number_conversions import write_bool_number_conversions
from .boolean_reductions import lower_boolean_reductions
from .brace_initializers import type_brace_initializers
from .buffer_strides import materialize_buffer_strides
from .builtin_input_reads import pass_builtin_inputs
from .builtin_names import resolve_builtin_names
from .builtin_output_writes import (
    convert_signed_builtin_outputs,
    declare_builtin_outputs,
)
from .builtin_stage_functions import refuse_misplaced_builtin_functions
from .builtin_stage_identifiers import refuse_misplaced_builtin_identifiers
from .builtin_stages import refuse_misplaced_builtins
from .builtin_values import BuiltinValueUnsupportedError, canonicalize_builtin_values
from .colour_attachment_inputs import refuse_colour_attachment_inputs
from .compute_entry_resources import (
    ComputeEntryResourceError,
    hoist_compute_entry_resources,
    separate_compute_entry_resources,
)
from .compute_entry_values import lower_compute_entry_values
from .compute_input_parameters import (
    ComputeInputParameterError,
    lower_compute_input_parameters,
)
from .constant_buffer_layouts import hoist_constant_buffer_layouts
from .constant_buffer_size import (
    ConstantBufferTooLargeError,
    refuse_large_constant_buffers,
)
from .constant_calls import fold_constant_calls
from .constant_extents import fold_constant_extents, fold_stage_layout_counts
from .constant_reference_layouts import (
    ConstantReferenceLayoutError,
    hoist_constant_reference_layouts,
)
from .debug_printf import (
    DebugPrintfUnsupportedError,
    DebugPrintfValueUnsupportedError,
    refuse_debug_printf,
    refuse_debug_printf_values,
)
from .declaration_scopes import separate_initializer_scopes
from .declared_functions import UndeclaredFunctionError, refuse_undeclared_functions
from .declared_identifiers import (
    UndeclaredIdentifierError,
    generate_refusing_undeclared_identifiers,
    record_undeclared_identifiers,
)
from .declared_types import (
    UndeclaredTypeError,
    VectorElementTypeError,
    refuse_undeclared_types,
    shared_dead_functions,
)
from .default_buffer_layouts import mark_default_buffer_layouts
from .descriptor_arrays import (
    DescriptorArrayUnsupportedError,
    flatten_descriptor_arrays,
)
from .device_private_globals import (
    DevicePrivateGlobalUnsupportedError,
    lower_device_private_globals,
)
from .device_references import (
    DeviceReferenceUnsupportedError,
    lower_device_struct_references,
)
from .device_variables import (
    DeviceVariableUnsupportedError,
    refuse_device_variables,
)
from .dxr_ray_interfaces import (
    DxrRayInterfaceUnsupportedError,
    lower_dxr_ray_interfaces,
)
from .enum_values import lower_enum_values
from .feedback_textures import FeedbackTextureUnsupportedError, refuse_feedback_textures
from .fixed_samplers import bind_fixed_samplers
from .float_relations import lower_float_relations
from .fragment_colour_outputs import (
    FragmentColourOutputUnsupportedError,
    name_fragment_colour_outputs,
)
from .fragment_rate_barycentrics import (
    MetalBarycentricsUnsupportedError,
    lower_shading_rate_flags,
    refuse_mixed_metal_barycentrics,
)
from .function_name_collisions import rename_colliding_functions
from .generic_struct_defaults import fill_generic_struct_defaults
from .geometry_streams import GeometryStreamUnsupportedError, lower_geometry_streams
from .glsl_mesh_stages import GlslMeshStageUnsupportedError, raise_glsl_mesh_stages
from .half import HalfFloatUnsupportedError, legalize_half_floats
from .hit_objects import HitObjectUnsupportedError, refuse_hit_objects
from .hlsl_geometry_streams import (
    HlslGeometryStreamUnsupportedError,
    raise_glsl_geometry_streams,
)
from .hlsl_ray_payloads import (
    HlslRayPayloadUnsupportedError,
    annotate_hlsl_ray_payloads,
)
from .hlsl_stage_interfaces import (
    HlslStageInterfaceUnsupportedError,
    legalize_hlsl_stage_interfaces,
)
from .hlsl_tess_factors import TessFactorUnsupportedError, fit_tess_factors_to_domain
from .hlsl_unsigned_system_values import deliver_unsigned_system_values
from .implicit_lod import ImplicitLodStageUnsupportedError, legalize_implicit_lod
from .initializer_shapes import (
    InitializerShapeMismatchError,
    refuse_initializer_shape_mismatches,
)
from .integer_dots import lower_integer_dots
from .integer_math import IntegerMathError, lower_integer_math
from .interface_block_instances import (
    InterfaceBlockInstanceUnsupportedError,
    declare_interface_block_instances,
)
from .intersection_results import (
    IntersectionResultUnsupportedError,
    lower_intersection_results,
)
from .intrinsic_named_functions import (
    IntrinsicOverloadAmbiguousError,
    resolve_intrinsic_named_functions,
)
from .libm_binary64 import Binary64MathError, lower_binary64_math
from .local_structs import LocalStructUnsupportedError, hoist_local_structs
from .lower import Lowerer, RuleInexpressibleError
from .matrix_spellings import (
    AmbiguousMatrixSpellingError,
    refuse_ambiguous_matrix_spellings,
)
from .member_placements import refuse_unplaced_member_offsets
from .memory_dereferences import index_memory_dereferences
from .memory_pointers import lower_memory_pointers
from .metal_argument_buffers import legalize_metal_resource_types
from .metal_math_spellings import lower_metal_math_spellings
from .metal_ray_dispatch import (
    MetalRayDispatchUnsupportedError,
    lower_metal_ray_dispatch,
)
from .metal_runtime_types import MetalRuntimeTypeUnsupportedError
from .metal_vector_scalar_operands import convert_metal_vector_scalar_operands
from .module_stage_outputs import adopt_module_stage_outputs
from .narrow import NarrowIntegerUnsupportedError, legalize_narrow_integers
from .narrow_arithmetic import wrap_narrow_arithmetic
from .narrow_storage import legalize_narrow_storage
from .non_uniform_indices import strip_non_uniform_qualifiers
from .opaque_structs import OpaqueStructUnsupportedError, legalize_opaque_struct_members
from .packed_members import PackedMemberLayoutError, refuse_unplaced_packed_members
from .partitioned_waves import (
    PartitionedWaveUnsupportedError,
    lower_partitioned_wave_operations,
)
from .portable_math import PortableMathError, lower_portable_math
from .powi_helpers import PowiUnsupportedError, lower_powi_calls
from .program_families import discharge_program_families
from .push_constant_layouts import mark_push_constant_layouts
from .relative_vertex_ids import (
    RelativeVertexIdUnsupportedError,
    lower_relative_vertex_ids,
)
from .row_major_constant_members import store_row_major_constant_members_transposed
from .row_major_members import RowMajorMemberError, store_row_major_members_transposed
from .row_major_struct_members import (
    RowMajorStructMemberUnsupportedError,
    orient_row_major_buffer_struct_members,
    orient_row_major_struct_members,
)
from .rule_pragmas import take_declared_families
from .rule_table import FAMILIES, SOURCE_RULES, TARGET_ENTRIES, source_families
from .sampler_states import FixedSamplerStateUnsupportedError, legalize_sampler_states
from .scalar_brace_values import (
    ScalarBraceInitializerError,
    zero_empty_scalar_initializers,
)
from .scalar_swizzles import expand_scalar_swizzles
from .shader_execution_reordering import (
    ShaderExecutionReorderingUnsupportedError,
    refuse_shader_execution_reordering,
)
from .shader_records import (
    ShaderRecordBufferUnsupportedError,
    refuse_shader_record_buffers,
)
from .shadow_samples import ShadowSampleUnsupportedError, legalize_shadow_samples
from .sizeof_values import SizeofUnsupportedError, fold_sizeof_values
from .slang_vertex_indices import spell_slang_vertex_indices
from .spirv_instance_ids import InstanceIdUnsupportedError, lower_spirv_instance_ids
from .spirv_instructions import (
    SpirvOperationUnsupportedError,
    refuse_spirv_instructions,
)
from .stage_bound_functions import bind_stage_functions
from .stage_constant_blocks import (
    StageConstantBlockConflictError,
    hoist_stage_constant_blocks,
)
from .stage_interface_structs import (
    StageInterfaceUnsupportedError,
    gather_stage_interface_variables,
)
from .stage_io_arrays import PerVertexInputUnsupportedError, refuse_per_vertex_inputs
from .stage_private_variables import hoist_stage_private_variables
from .static_assertions import (
    StaticAssertionFailedError,
    StaticAssertionUnresolvedError,
    resolve_static_assertions,
)
from .static_locals import StaticLocalUnsupportedError, hoist_static_locals
from .storage_blocks import (
    SpirvArrayLengthUnsupportedError,
    normalize_spirv_storage_blocks,
)
from .storage_variables import StorageVariableUnsupportedError, lower_storage_variables
from .struct_constructor_conversions import convert_struct_constructor_arguments
from .struct_declarations import (
    ConflictingConstantError,
    ConflictingStructError,
    refuse_conflicting_structs,
)
from .struct_methods import StructMethodUnsupportedError, lower_struct_methods
from .struct_scalar_splats import expand_struct_scalar_splats
from .structured_layouts import (
    StructuredLayoutUnsupportedError,
    legalize_structured_layouts,
)
from .subgroup_rotations import WaveRotationUnsupportedError, lower_wave_rotations
from .subpass_inputs import SubpassInputUnsupportedError, lower_subpass_inputs
from .task_payload_storage import declare_task_payload_storage
from .template_assertions import resolve_template_assertions
from .tessellation_patches import (
    TessellationPatchUnsupportedError,
    lower_tessellation_patches,
)
from .texel_offsets import legalize_texel_offsets
from .texture_lod_clamp import refuse_texture_lod_clamp
from .texture_operands import (
    TextureOperandError,
    TextureOperandUnsupportedError,
    check_texture_operands,
    register_texture_operand_target,
)
from .texture_residency import declare_hlsl_residency_status, refuse_texture_residency
from .texture_swizzles import canonicalize_texture_swizzles
from .threadgroup_memory import place_threadgroup_memory
from .tuple_fields import TupleFieldUnsupportedError, refuse_tuple_fields
from .type_aliases import TypeAliasUnsupportedError, resolve_type_aliases
from .uniform_variables import lower_uniform_variables
from .union_word_views import UnionWordViewError, split_union_word_views
from .unsized_arrays import (
    StorageBufferParameterUnsupportedError,
    UnsizedArrayUnsupportedError,
    legalize_unsized_arrays,
)
from .vector_logic import lower_vector_logic
from .vertex_input_positions import (
    VertexInputPositionUnsupportedError,
    attribute_vertex_input_positions,
)
from .void_casts import VoidCastError, lower_void_casts
from .void_values import VoidValueError, refuse_void_values
from .vulkan_slots import bind_vulkan_slots
from .warp import CudaWarpIntrinsicUnsupportedError, legalize_cuda_warp_intrinsics
from .work_graph_nodes import (
    WorkGraphNodeError,
    WorkGraphUnsupportedError,
    check_work_graph_nodes,
    refuse_work_graph_nodes,
)
from .workgroup_collectives import (
    WorkgroupCollectiveError,
    lower_workgroup_collectives,
)
from .workgroup_uniform_load import (
    WorkgroupUniformLoadError,
    lower_workgroup_uniform_loads,
)
from .written_stage_inputs import copy_written_stage_inputs

__all__ = [
    "ConflictingConstantError",
    "ConflictingStructError",
    "AggregateEqualityOperandError",
    "AggregateEqualityUnsupportedError",
    "AmbiguousMatrixSpellingError",
    "ArrayConstructorUnsupportedError",
    "Binary64MathError",
    "BindingIndexUnresolvedError",
    "BitFieldUnsupportedError",
    "BlockMatrixOrderError",
    "BuiltinValueUnsupportedError",
    "ComputeEntryResourceError",
    "ComputeInputParameterError",
    "ConstantReferenceLayoutError",
    "DevicePrivateGlobalUnsupportedError",
    "PackedMemberLayoutError",
    "StageInterfaceUnsupportedError",
    "TessFactorUnsupportedError",
    "ConstantBufferTooLargeError",
    "CudaWarpIntrinsicUnsupportedError",
    "PartitionedWaveUnsupportedError",
    "PowiUnsupportedError",
    "WaveRotationUnsupportedError",
    "DebugPrintfUnsupportedError",
    "DebugPrintfValueUnsupportedError",
    "DescriptorArrayUnsupportedError",
    "DeviceReferenceUnsupportedError",
    "DeviceVariableUnsupportedError",
    "DxrRayInterfaceUnsupportedError",
    "FAMILIES",
    "FeedbackTextureUnsupportedError",
    "FixedSamplerStateUnsupportedError",
    "FragmentColourOutputUnsupportedError",
    "GeometryStreamUnsupportedError",
    "HalfFloatUnsupportedError",
    "GlslMeshStageUnsupportedError",
    "HitObjectUnsupportedError",
    "WorkGraphNodeError",
    "WorkGraphUnsupportedError",
    "WorkgroupCollectiveError",
    "WorkgroupUniformLoadError",
    "HlslGeometryStreamUnsupportedError",
    "RowMajorStructMemberUnsupportedError",
    "HlslRayPayloadUnsupportedError",
    "HlslStageInterfaceUnsupportedError",
    "ImplicitLodStageUnsupportedError",
    "InitializerShapeMismatchError",
    "IntegerMathError",
    "InterfaceBlockInstanceUnsupportedError",
    "IntersectionResultUnsupportedError",
    "IntrinsicOverloadAmbiguousError",
    "LocalStructUnsupportedError",
    "MetalBarycentricsUnsupportedError",
    "MetalRayDispatchUnsupportedError",
    "MetalRuntimeTypeUnsupportedError",
    "NarrowIntegerUnsupportedError",
    "OpaqueStructUnsupportedError",
    "PerVertexInputUnsupportedError",
    "PortableMathError",
    "RelativeVertexIdUnsupportedError",
    "InstanceIdUnsupportedError",
    "RuleInexpressibleError",
    "RowMajorMemberError",
    "RuleReport",
    "SOURCE_RULES",
    "ScalarBraceInitializerError",
    "ShaderExecutionReorderingUnsupportedError",
    "ShaderRecordBufferUnsupportedError",
    "ShadowSampleUnsupportedError",
    "SizeofUnsupportedError",
    "StaticAssertionFailedError",
    "StaticAssertionUnresolvedError",
    "SpirvArrayLengthUnsupportedError",
    "SpirvOperationUnsupportedError",
    "StageConstantBlockConflictError",
    "StaticLocalUnsupportedError",
    "StorageBufferParameterUnsupportedError",
    "StorageVariableUnsupportedError",
    "StructMethodUnsupportedError",
    "SubpassInputUnsupportedError",
    "TextureOperandError",
    "TextureOperandUnsupportedError",
    "VertexInputPositionUnsupportedError",
    "TARGET_ENTRIES",
    "TessellationPatchUnsupportedError",
    "TupleFieldUnsupportedError",
    "TypeAliasUnsupportedError",
    "UndeclaredFunctionError",
    "UndeclaredIdentifierError",
    "UndeclaredTypeError",
    "UnionWordViewError",
    "UnsizedArrayUnsupportedError",
    "VectorElementTypeError",
    "VoidCastError",
    "VoidValueError",
    "apply_rule_carrying",
    "generate_refusing_undeclared_identifiers",
    "check_texture_operands",
    "register_texture_operand_target",
]


@dataclass
class RuleReport:
    """What the passes did: operations annotated per family, how they were discharged, and what stayed unknown."""

    source: str
    target: str
    annotated: dict = field(default_factory=dict)
    discharged: dict = field(default_factory=dict)
    unresolved: int = 0
    configurations: set = field(default_factory=set)

    def count(self, family):
        self.annotated[family] = self.annotated.get(family, 0) + 1

    def to_json(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "annotated": dict(sorted(self.annotated.items())),
            "discharged": dict(sorted(self.discharged.items())),
            "unresolved": self.unresolved,
            "configurations": sorted(self.configurations),
        }


def _place_builtin_inputs(program, target, entry_point):
    """Read the compute inputs ``target`` takes no parameter for, then pass helpers the built-ins they read."""
    lower_compute_input_parameters(program, target)
    pass_builtin_inputs(program, target, entry_point)


def _shape_initializers(program, report):
    """Give initializer lists the shape of the type they initialize, and refuse vectors and matrices of another."""
    zero_empty_scalar_initializers(program, report.target)
    type_brace_initializers(program, report.source, report.target)
    refuse_initializer_shape_mismatches(program, report.source, report.target)


def _lower_boolean_operations(program, target):
    """Vector ``&&``/``||``, then ``any``/``all``, then the conversions between ``bool`` and numbers."""
    lower_vector_logic(program, target)
    lower_boolean_reductions(program, target)
    write_bool_number_conversions(program, target)


def _lower_math_calls(program, target):
    """Built-in math calls ``target`` lacks: C's functions, ``dot`` of integers and Metal's spellings."""
    lower_portable_math(program, target)
    lower_integer_dots(program, target)
    lower_metal_math_spellings(program, target)


def _place_compute_memory(program, source, target):
    """Compute entry parameters where ``target`` takes them, and pointers as the memory they point into."""
    lower_compute_entry_values(program, target)
    hoist_compute_entry_resources(program, target)
    separate_compute_entry_resources(program, target)
    lower_memory_pointers(program, target, source)


def _settle_storage_blocks(program, report):
    """SPIR-V's storage blocks in GLSL's forms, and as structured buffers where the target has only those."""
    normalize_spirv_storage_blocks(program, report.source, report.target)
    declare_blocks_as_buffers(program, report.target)


def _lay_out_buffers(program, source, target):
    """Storage buffers as words where ``target`` would lay their elements out differently, and their strides."""
    legalize_narrow_storage(program, source, target)
    mark_default_buffer_layouts(program, target)
    legalize_structured_layouts(program, target)
    materialize_buffer_strides(program, target)


def _settle_bindings(program, target):
    """Index attributes as numbers, and the numbers Vulkan uses where ``target`` has one per resource."""
    fold_binding_constants(program, target)
    bind_vulkan_slots(program, target)


def apply_rule_carrying(program, source, target, entry_point=None) -> RuleReport:
    """Annotate ``program`` (a CrossGL ``ShaderNode``) with ``source``'s rules and lower them for ``target``.

    Structures declared in function bodies first move to module scope under fresh names (:mod:`.local_structs`). Two
    different structures of one name in a scope are then refused with :class:`ConflictingStructError`, two different
    program constants of one name with :class:`ConflictingConstantError`, and a repeated identical one is kept once
    (:mod:`.struct_declarations`). Workgroup reductions, scans, votes and broadcasts become calls of CrossGL helpers
    that combine the invocations' values through a ``shared`` array, on every target that does not write them itself,
    or are refused with :class:`WorkgroupCollectiveError` (:mod:`.workgroup_collectives`). Shader-scope functions that
    name a stage's declarations become functions of the stages that call them (:mod:`.stage_bound_functions`).
    Structure member functions then become free functions taking the receiver first (:mod:`.struct_methods`). A ``gl_``
    built-in value attribute CrossGL does not define is refused with :class:`BuiltinValueUnsupportedError`, and the
    aliases ``gl_IsFrontFace`` and ``gl_FragStencilRefARB`` take their canonical names (:mod:`.builtin_names`). A
    ``gl_`` built-in used in a stage or direction GLSL does not declare it for is refused (:mod:`.builtin_stages`). So
    is one that a function body of the stage names directly (:mod:`.builtin_stage_identifiers`). Direct3D's
    base-exclusive vertex ID ``gl_RelativeVertexID`` (HLSL ``SV_VertexID``) is then spelled for the target:
    ``SV_VertexID`` on Direct3D and Slang, the vertex index minus the base vertex elsewhere
    (:mod:`.relative_vertex_ids`). Non-square ``floatNxM`` matrix spellings, whose shape depends on the language, are
    refused with :class:`AmbiguousMatrixSpellingError` (:mod:`.matrix_spellings`).
    Calls of program functions in compile-time initializers and ``static_assert`` conditions become their values,
    evaluated at translation time (:mod:`.constant_calls`).
    Index attributes that name enumerators or integer constants (``@buffer(BufferIndexVertices)``,
    ``@location(BASE + 1)``) first become integer literals, and one that names anything else is refused with
    :class:`BindingIndexUnresolvedError`; WGSL output keeps a name the program does not declare, for the host to
    declare (:mod:`.binding_constants`). Vulkan-only slots bind Rust and WGSL output (:mod:`.vulkan_slots`).
    User functions named like texture or image built-ins are then renamed, with the calls that resolve to them
    (:mod:`.intrinsic_named_functions`), so no later pass or generator reads such a call as the built-in. Calls of
    CrossGL's integer combinatorics functions (``gcd``, ``lcm``, ``factorial``, ``comb``, ``perm``) become calls of
    CrossGL helpers for every target, or are refused with :class:`IntegerMathError` (:mod:`.integer_math`). ``sizeof``
    then becomes its byte count where every target agrees on it, and ``metal_sizeof`` its byte count with MSL's
    layout; other operands are refused with :class:`SizeofUnsupportedError` (:mod:`.sizeof_values`). Every use of a
    type alias then names the aliased type, the MSL, HLSL and GLSL generators keeping program-scope aliases
    (:mod:`.type_aliases`), and C's pointer notation on buffers and arrays becomes indexing for the targets without
    pointers (:mod:`.memory_dereferences`). For targets other than Metal, an intersection entry that returns Metal's
    result structure becomes a ``void`` entry that calls ``ReportHit`` (:mod:`.intersection_results`). Each
    ``static_assert`` is then checked and removed, a false or unevaluable one being refused with
    :class:`StaticAssertionFailedError` or :class:`StaticAssertionUnresolvedError`
    (:mod:`.static_assertions`). Scalar brace initializers become zero or their single converted value,
    and excess scalar values are refused (:mod:`.scalar_brace_values`). GLSL's
    ``stpq`` swizzles are spelled ``xyzw``, which every target accepts (:mod:`.texture_swizzles`), and swizzles of
    scalars become vector constructors (:mod:`.scalar_swizzles`). For targets without whole-value equality on
    structures and arrays, ``==`` and ``!=`` on them compare member by member (:mod:`.aggregate_equality`).
    ``&&``/``||`` on boolean vectors become ``and``/``or`` for HLSL and GLSL, and both forms ``&``/``|`` for WGSL (:mod:`.vector_logic`). For GLSL, WGSL and MSL, ``any``
    and ``all`` of a numeric vector reduce its conversion to a boolean vector, and of a scalar become the scalar
    converted to ``bool`` (:mod:`.boolean_reductions`). WGSL, Rust, Mojo and SPIR-V get the implicit conversions
    between ``bool`` and numbers written out (:mod:`.bool_number_conversions`). For OpenGL, SPIR-V,
    Metal, CUDA and HIP, HLSL-style atomic calls that return the previous value through an ``out`` argument become the
    value-returning forms, and for HLSL value-returning atomics on group-shared and other non-buffer destinations take
    HLSL's ``out`` argument (:mod:`.atomic_forms`). Fragment outputs with a ``COLORn`` semantic become colour
    attachment ``n`` (``@gl_FragData[n]``, :mod:`.fragment_colour_outputs`). A position built-in on a vertex input
    names the ``Position`` vertex attribute for targets other than HLSL (:mod:`.vertex_input_positions`). Built-in value
    attributes (``@builtin(...)``, ``@SV_*``, ``@gl_*``) take the spelling the target's generator reads, a built-in the
    target cannot express being refused with :class:`BuiltinValueUnsupportedError` (:mod:`.builtin_values`). So is an
    ``SV_`` semantic Direct3D does not define or an index its kind does not take (:mod:`.system_values`). For HLSL, MSL,
    SPIR-V and Slang, the plain-value parameters of ``@ compute fn`` entries move into one constant block per entry
    (:mod:`.compute_entry_values`), and compute inputs in a structure or of another type than their own become locals
    (:mod:`.compute_input_parameters`). Slang, WGSL and Rust get functions that name the memory their pointer
    parameters point into (:mod:`.memory_pointers`). For MSL and HLSL, a vertex or fragment stage's stage-level
    interface variables become the entry point's input and output structures (:mod:`.stage_interface_structs`). A
    structure an HLSL or Slang program converts from one scalar, ``(S)0``, is written member by member
    (:mod:`.struct_scalar_splats`). A structure constructor argument whose type converts implicitly to its member's
    type is converted explicitly (:mod:`.struct_constructor_conversions`).
    For GLSL and SPIR-V, an HLSL-style geometry stage's input primitive and output stream become GLSL's per-vertex
    inputs, stage outputs and ``EmitVertex()`` (:mod:`.geometry_streams`); for HLSL a GLSL-style geometry stage
    becomes the stream form (:mod:`.hlsl_geometry_streams`), and for HLSL and MSL a GLSL-style mesh or task stage's
    output arrays and task payload become entry parameters (:mod:`.glsl_mesh_stages`), while for GLSL and SPIR-V a
    module-scope ``groupshared`` task payload is declared in task-payload storage (:mod:`.task_payload_storage`).
    HLSL-style hull and domain stages become GLSL tessellation stages that exchange per-vertex arrays, patch variables and tessellation levels, the
    hull's patch-constant function running in invocation 0 after a barrier (:mod:`.tessellation_patches`).
    SPIR-V storage block variables are then rewritten into the hub's buffer forms (:mod:`.storage_blocks`), std430
    blocks into structured buffers for Rust and Mojo (:mod:`.block_buffers`), and ``buffer T name[]`` declarations
    into structured buffers or buffer blocks, any other unsized array of values being refused with
    :class:`UnsizedArrayUnsupportedError` (:mod:`.unsized_arrays`). Where the source's layout was
    requested, buffers with 8- or 16-bit values become buffers of words (:mod:`.narrow_storage`). Buffers with a declared
    layout the target lays out differently become buffers of words (:mod:`.structured_layouts`), a
    ``buffer_dimensions`` stride output the target cannot query becomes the element stride as a constant
    (:mod:`.buffer_strides`), ``ConstantBuffer<T>`` declarations with a layout the target's constant buffers do not
    give constant blocks holding one ``T`` (:mod:`.constant_buffer_layouts`), push-constant blocks keeping their std430
    layout for HLSL (:mod:`.push_constant_layouts`), and constant
    references with a declared layout module constant buffers that keep it (:mod:`.constant_reference_layouts`);
    storage whose layout would move its packed vector members is refused (:mod:`.packed_members`). For targets that build arrays
    only in aggregate initializers, other array constructors become initializer lists or named locals
    (:mod:`.array_values`), and Metal callees that write an ``in`` array parameter get a copy of it
    (:mod:`.array_parameters`). For GLSL, an entry point's stage inputs and built-in values that its body writes are
    copied into locals, since GLSL inputs are read-only (:mod:`.written_stage_inputs`). ``a.length()`` of a sized
    array then becomes its element count for targets without that method (:mod:`.array_length`). Fixed sampler state
    (``sampler(...)`` constructors) becomes a bound sampler with a host record for Direct3D, Vulkan and OpenGL
    (:mod:`.fixed_samplers`), and is validated and refused for targets that cannot declare it (:mod:`.sampler_states`).
    Metal's threadgroup arguments and variables take the form each target gives workgroup memory
    (:mod:`.threadgroup_memory`). Shader Model 6.9 hit objects (``dx::HitObject``) are refused for every target but
    Direct3D (:mod:`.hit_objects`). Shader record buffers are refused for targets without a shader binding table
    (:mod:`.shader_records`), debug prints for targets that cannot print from a shader and debug prints whose value is
    read for targets whose print has no such value (:mod:`.debug_printf`), and minimum-LOD clamped samples for targets
    that cannot attach the clamp to a sample (:mod:`.texture_lod_clamp`), and texture residency queries for targets
    that do not lower them (:mod:`.texture_residency`). Sampler feedback textures are refused for every target but
    Direct3D (:mod:`.feedback_textures`). GLSL-style mesh and ray stage interfaces are rewritten or refused for HLSL
    (:mod:`.hlsl_stage_interfaces`), and the structures used as ray payloads are declared with payload access
    qualifiers (:mod:`.hlsl_ray_payloads`). Shader Model 6.9 shader execution reordering (``dx::MaybeReorderThread``)
    is refused for every target but Direct3D, which writes the call back unchanged
    (:mod:`.shader_execution_reordering`). Slot attributes that name an integer constant or enumerator are folded to it
    (:mod:`.binding_constants`). User functions that share a name with a module-scope value are renamed
    (:mod:`.function_name_collisions`). A block-level ``row_major`` on a constant buffer or block instance is placed on
    its matrix members (:mod:`.block_matrix_orders`). Row-major struct members are stored as their column-major
    transpose, with every use rewritten, for targets whose structs cannot carry a matrix layout
    (:mod:`.row_major_members`), and so are the row-major members of Metal's unmarked constant blocks
    (:mod:`.row_major_constant_members`). Mutable stage-scope values become module-scope ``static`` variables for the
    targets that declare per-invocation storage at module scope (:mod:`.stage_private_variables`). For targets whose
    texel offsets are constant expressions, constant locals are forwarded into the offsets of texel lookups and
    constant-trip ``for`` loops computing them are unrolled (:mod:`.texel_offsets`). Vulkan subpass inputs become texel
    fetches at the fragment's pixel for targets without input attachments (:mod:`.subpass_inputs`). Fragment built-in
    inputs read by name are passed to the HLSL and MSL entry point and its helpers (:mod:`.builtin_input_reads`). For
    them, the built-in outputs a vertex or fragment stage writes by name and its ``in``/``out`` variables become
    stage-level interface variables, and ``int`` ones carrying a ``uint`` system value are retyped with conversions at
    each use (:mod:`.builtin_output_writes`). The GLSL shading-rate flag constants become their values for every target
    but GLSL, and a Metal fragment stage reading barycentrics with and without perspective is refused
    (:mod:`.fragment_rate_barycentrics`). Non-uniform resource index qualifiers are dropped for targets that have none
    (:mod:`.non_uniform_indices`). GLSL sampling functions on shadow samplers become CrossGL's explicit compare forms;
    for GLSL targets only the gathers and explicit-level samples do (:mod:`.shadow_samples`). Implicit-LOD samples
    reached from vertex, geometry, tessellation and ray stages take an explicit base level for targets that sample
    implicitly only in fragment shaders, and bias, derivative and LOD-query operations there are refused
    (:mod:`.implicit_lod`). Structs holding samplers, textures or images are flattened into separate resources for
    SPIR-V, or refused with :class:`OpaqueStructUnsupportedError` (:mod:`.opaque_structs`), and arrays of arrays of
    resources become one-dimensional descriptor arrays (:mod:`.descriptor_arrays`).
    CUDA warp shuffles are then emulated or refused for targets without CUDA warps (:mod:`.warp`), and partitioned
    wave reductions and scans become loops over the subgroup's lanes, or are refused with
    :class:`PartitionedWaveUnsupportedError` (:mod:`.partitioned_waves`), and subgroup rotations become
    ``WaveReadLaneAt`` reads of the rotated lane (:mod:`.subgroup_rotations`). HLSL's
    ``countbits``, ``reversebits``, ``firstbithigh`` and ``firstbitlow`` become the GLSL functions with HLSL's
    ``uint`` results on targets without them, and bit counts, bit reversals and signed ``abs`` of 8- and 16-bit
    integers are spelled on 32-bit operands, so 32-bit carriers compute them at the value's width
    (:mod:`.bit_functions`). Calls of CrossGL's ``powi`` and ``powif`` become calls of CrossGL helpers on targets
    other than CUDA and HIP, or are refused with :class:`PowiUnsupportedError` (:mod:`.powi_helpers`), and ``dot`` of
    integer vectors calls of helpers for targets with a floating-point ``dot`` only (:mod:`.integer_dots`). Binary16 values
    (:mod:`.half`) and narrow integers (:mod:`.narrow`) are then legalized for targets that compute them in 32-bit
    registers; on Metal, DirectX, CUDA and HIP, which compute them with integer promotion, the narrow results of a
    non-promoting source's arithmetic are converted back to their types (:mod:`.narrow_arithmetic`). A SPIR-V
    operation the importer kept as a call is then refused with :class:`SpirvOperationUnsupportedError` for every
    target but CrossGL (:mod:`.spirv_instructions`). After the rule intrinsics are lowered, binary64 ``exp``,
    ``exp2``, ``log``, ``log2`` and ``pow`` calls become calls of CrossGL helpers on the targets whose built-ins
    take binary32 at most (:mod:`.libm_binary64`). Bit-field members are packed into unsigned words
    (:mod:`.bit_fields`). Families a target meets for the whole program, such as ``fp_ieee``, are discharged last
    (:mod:`.program_families`). The AST is rewritten in place. Raises :class:`RuleInexpressibleError` when the target
    cannot express a rule, :class:`HalfFloatUnsupportedError` for a binary16 construct the target cannot compute
    exactly, :class:`NarrowIntegerUnsupportedError` for a narrow-integer construct it cannot carry, and
    :class:`CudaWarpIntrinsicUnsupportedError` for a CUDA warp intrinsic it cannot compute with CUDA's lanes.
    The report's JSON form is also stored in ``program.annotations["rule_carrying"]``.
    ``entry_point`` names the entry a translation selects, or the sequence of entries it writes one artifact each
    for: the undeclared-name checks then skip the functions no such entry reaches (:mod:`.declared_types`).
    """
    report = RuleReport(source=str(source or ""), target=str(target or ""))
    declared_families = take_declared_families(program, report.target)
    hoist_local_structs(program, report.target)
    refuse_conflicting_structs(program, report.target)
    fill_generic_struct_defaults(program, report.target)
    lower_workgroup_collectives(program, report.target)
    bind_stage_functions(program)
    lower_struct_methods(program, report.target)
    hoist_stage_constant_blocks(program, report.target)
    distribute_block_matrix_orders(program, report.target)
    resolve_template_assertions(program, report.target)
    refuse_work_graph_nodes(program, report.target)
    check_work_graph_nodes(program, report.target)
    # These three passes only read the program, so they share one computation of its unreachable functions.
    with shared_dead_functions():
        refuse_undeclared_types(program, report.target, entry_point)
        record_undeclared_identifiers(program, report.target, entry_point)
        refuse_undeclared_functions(program, report.target, entry_point)
    lower_void_casts(program, report.target)
    refuse_void_values(program, report.target)
    refuse_tuple_fields(program, report.target)
    resolve_builtin_names(program, report.target)
    refuse_misplaced_builtins(program, report.target)
    refuse_misplaced_builtin_identifiers(program, report.target)
    refuse_misplaced_builtin_functions(program, report.target)
    lower_relative_vertex_ids(program, report.target)
    lower_spirv_instance_ids(program, report.target)
    refuse_ambiguous_matrix_spellings(program, report.target)
    refuse_hit_objects(program, report.target)
    refuse_shader_execution_reordering(program, report.target)
    legalize_metal_resource_types(program, report.target)
    refuse_device_variables(program, report.target)
    fold_constant_calls(program, report.target)
    _settle_bindings(program, report.target)
    fold_constant_extents(program, report.target)
    fold_stage_layout_counts(program, report.target)
    resolve_intrinsic_named_functions(program)
    rename_colliding_functions(program)
    lower_integer_math(program, report.target)
    hoist_stage_private_variables(program, report.target)
    hoist_static_locals(program, report.target)
    lower_device_private_globals(program, report.target)
    lower_workgroup_uniform_loads(program, report.target)
    orient_row_major_buffer_struct_members(program, report.target)
    store_row_major_members_transposed(program, report.target, report.source)
    store_row_major_constant_members_transposed(program, report.target)
    legalize_texel_offsets(program, report.target)
    fold_sizeof_values(program, report.target)
    resolve_type_aliases(program, report.target)
    index_memory_dereferences(program, report.target)
    lower_bit_fields(program, report.target)
    lower_intersection_results(program, report.target)
    lower_storage_variables(program, report.target)
    lower_uniform_variables(program, report.target)
    orient_row_major_struct_members(program, report.target)
    resolve_static_assertions(program, report.target)
    _shape_initializers(program, report)
    _lower_math_calls(program, report.target)
    lower_powi_calls(program, report.target)
    lower_float_relations(program, report.target)
    lower_enum_values(program, report.target)
    split_union_word_views(program, report.target)
    lower_device_struct_references(program, report.target)
    place_threadgroup_memory(program, report.target)
    separate_initializer_scopes(program, report.source, report.target)
    canonicalize_texture_swizzles(program)
    expand_scalar_swizzles(program)
    lower_aggregate_equality(program, report.target)
    _lower_boolean_operations(program, report.target)
    lower_subpass_inputs(program, report.target)
    strip_non_uniform_qualifiers(program, report.target)
    canonicalize_atomic_calls(program, report.target)
    hlsl_out_argument_atomics(program, report.target)
    lower_shading_rate_flags(program, report.target)
    refuse_mixed_metal_barycentrics(program, report.target)
    declare_builtin_outputs(program, report.target)
    spell_slang_vertex_indices(program, report.target)
    _place_builtin_inputs(program, report.target, entry_point)
    name_fragment_colour_outputs(program, report.target)
    attribute_vertex_input_positions(program, report.target)
    canonicalize_builtin_values(program, report.target)
    deliver_unsigned_system_values(program, report.target)
    _place_compute_memory(program, report.source, report.target)
    adopt_module_stage_outputs(program, report.target)
    convert_signed_builtin_outputs(program, report.target)
    gather_stage_interface_variables(program, report.target)
    fit_tess_factors_to_domain(program, report.target)
    expand_struct_scalar_splats(program, report.source, report.target)
    convert_metal_vector_scalar_operands(program, report.source)
    convert_struct_constructor_arguments(program)
    lower_tessellation_patches(program, report.target)
    lower_geometry_streams(program, report.target)
    raise_glsl_geometry_streams(program, report.target)
    raise_glsl_mesh_stages(program, report.target)
    declare_task_payload_storage(program, report.target)
    lower_dxr_ray_interfaces(program, report.target)
    lower_metal_ray_dispatch(program, report.target)
    declare_interface_block_instances(program, report.target)
    _settle_storage_blocks(program, report)
    legalize_unsized_arrays(program, report.target)
    _lay_out_buffers(program, report.source, report.target)
    refuse_unplaced_member_offsets(program, report.target)
    mark_push_constant_layouts(program, report.target)
    hoist_constant_buffer_layouts(program, report.target)
    hoist_constant_reference_layouts(program, report.target)
    refuse_unplaced_packed_members(program, report.target)
    hoist_array_constructors(program, report.target)
    copy_written_array_parameters(program, report.target)
    copy_written_stage_inputs(program, report.target)
    refuse_per_vertex_inputs(program, report.target)
    bind_fixed_samplers(program, report.target)
    refuse_colour_attachment_inputs(program, report.target)
    legalize_sampler_states(program, report.target)
    refuse_shader_record_buffers(program, report.target)
    refuse_debug_printf(program, report.target)
    refuse_debug_printf_values(program, report.source, report.target)
    check_texture_operands(program, report.target)
    refuse_texture_lod_clamp(program, report.target)
    refuse_texture_residency(program, report.target)
    refuse_feedback_textures(program, report.target)
    declare_hlsl_residency_status(program, report.target)
    fold_array_lengths(program, report.target)
    refuse_large_constant_buffers(program, report.target)
    legalize_hlsl_stage_interfaces(program, report.target)
    annotate_hlsl_ray_payloads(program, report.target)
    legalize_opaque_struct_members(program, report.target)
    flatten_descriptor_arrays(program, report.target)
    legalize_shadow_samples(program, report.target)
    legalize_implicit_lod(program, report.target)
    legalize_cuda_warp_intrinsics(program, report.target, entry_point)
    lower_partitioned_wave_operations(program, report.target)
    lower_wave_rotations(program, report.target)
    legalize_half_floats(program, report.source, report.target)
    legalize_bit_functions(program, report.source, report.target)
    legalize_narrow_integers(program, report.source, report.target)
    wrap_narrow_arithmetic(program, report.source, report.target)
    refuse_spirv_instructions(program, report.target)
    Annotator(program, report.source, report, declared_families).run()
    Lowerer(program, report.target, report).run()
    lower_binary64_math(program, report.target)
    discharge_program_families(
        program, source_families(report.source) | declared_families, report
    )
    annotations = getattr(program, "annotations", None)
    if isinstance(annotations, dict):
        annotations["rule_carrying"] = report.to_json()
    return report
