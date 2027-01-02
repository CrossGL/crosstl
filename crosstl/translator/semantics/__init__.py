"""Rule carrying: carry the source language's operation rules through CrossGL and discharge them per target.

``apply_rule_carrying(program, source, target)`` annotates the CrossGL AST with the rules ``source`` defines
(:mod:`.annotate`) and lowers them for ``target`` (:mod:`.lower`) as the rule table says (:mod:`.rule_table`). It
runs on every translation between parsing the CrossGL AST and target code generation. See
docs/source/adr/0001-rule-carrying.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..entry_names import entry_name
from .aggregate_equality import (
    AggregateEqualityOperandError,
    AggregateEqualityUnsupportedError,
)
from .array_values import ArrayConstructorUnsupportedError
from .binding_constants import BindingIndexUnresolvedError
from .bit_fields import BitFieldUnsupportedError
from .block_matrix_orders import BlockMatrixOrderError
from .builtin_values import BuiltinValueUnsupportedError
from .compute_entry_resources import ComputeEntryResourceError
from .compute_input_parameters import ComputeInputParameterError
from .constant_buffer_size import ConstantBufferTooLargeError
from .constant_reference_layouts import ConstantReferenceLayoutError
from .debug_printf import DebugPrintfUnsupportedError, DebugPrintfValueUnsupportedError
from .declared_functions import UndeclaredFunctionError
from .declared_identifiers import (
    UndeclaredIdentifierError,
    generate_refusing_undeclared_identifiers,
)
from .declared_types import UndeclaredTypeError, VectorElementTypeError
from .descriptor_arrays import DescriptorArrayUnsupportedError
from .device_private_globals import DevicePrivateGlobalUnsupportedError
from .device_variables import DeviceVariableUnsupportedError
from .dxr_ray_interfaces import DxrRayInterfaceUnsupportedError
from .feedback_textures import FeedbackTextureUnsupportedError
from .flat_arrays import WalkedArrayError
from .fragment_colour_outputs import (
    FragmentColourOutputUnsupportedError,
    name_fragment_colour_outputs,
)
from .geometry_streams import GeometryStreamUnsupportedError
from .glsl_mesh_stages import GlslMeshStageUnsupportedError
from .half import HalfFloatUnsupportedError, legalize_half_floats
from .hit_objects import HitObjectUnsupportedError
from .hlsl_geometry_streams import HlslGeometryStreamUnsupportedError
from .hlsl_ray_payloads import HlslRayPayloadUnsupportedError
from .hlsl_stage_interfaces import HlslStageInterfaceUnsupportedError
from .hlsl_tess_factors import TessFactorUnsupportedError
from .hub_types import KEEPS_NARROW_TYPES
from .implicit_lod import ImplicitLodStageUnsupportedError
from .initializer_shapes import InitializerShapeMismatchError
from .integer_math import IntegerMathError
from .interface_block_instances import InterfaceBlockInstanceUnsupportedError
from .intersection_results import IntersectionResultUnsupportedError
from .intrinsic_named_functions import IntrinsicOverloadAmbiguousError
from .libm_binary64 import Binary64MathError
from .local_structs import LocalStructUnsupportedError
from .lower import RuleInexpressibleError
from .matrix_spellings import AmbiguousMatrixSpellingError
from .metal_ray_dispatch import MetalRayDispatchUnsupportedError
from .metal_runtime_types import MetalRuntimeTypeUnsupportedError
from .narrow import (
    PROMOTING_SOURCES,
    NarrowIntegerUnsupportedError,
    legalize_narrow_integers,
)
from .nested_stage_interfaces import NestedStageInterfaceError
from .opaque_structs import OpaqueStructUnsupportedError, legalize_opaque_struct_members
from .packed_members import PackedMemberLayoutError
from .partitioned_waves import PartitionedWaveUnsupportedError
from .passes import GROUPS, stages
from .portable_math import PortableMathError
from .powi_helpers import PowiUnsupportedError
from .program_words import ProgramWords, program_words
from .relative_vertex_ids import RelativeVertexIdUnsupportedError
from .returned_pointers import WrittenCallError
from .row_major_members import RowMajorMemberError
from .row_major_struct_members import RowMajorStructMemberUnsupportedError
from .rule_pragmas import take_declared_families
from .rule_table import FAMILIES, SOURCE_RULES, TARGET_ENTRIES
from .sampler_states import FixedSamplerStateUnsupportedError
from .scalar_brace_values import EnumInitializerError, ScalarBraceInitializerError
from .shader_execution_reordering import ShaderExecutionReorderingUnsupportedError
from .shader_records import ShaderRecordBufferUnsupportedError
from .shadow_samples import ShadowSampleUnsupportedError, legalize_shadow_samples
from .sizeof_values import SizeofUnsupportedError
from .spirv_instance_ids import InstanceIdUnsupportedError
from .spirv_instructions import SpirvOperationUnsupportedError
from .stage_constant_blocks import (
    StageConstantBlockConflictError,
    hoist_stage_constant_blocks,
)
from .stage_interface_structs import StageInterfaceUnsupportedError
from .stage_io_arrays import PerVertexInputUnsupportedError
from .static_assertions import (
    StaticAssertionFailedError,
    StaticAssertionUnresolvedError,
    resolve_static_assertions,
)
from .static_locals import StaticLocalUnsupportedError
from .storage_blocks import (
    SpirvArrayLengthUnsupportedError,
    normalize_spirv_storage_blocks,
)
from .storage_variables import StorageVariableUnsupportedError
from .struct_declarations import ConflictingConstantError, ConflictingStructError
from .struct_methods import StructMethodUnsupportedError
from .structured_layouts import StructuredLayoutUnsupportedError
from .subgroup_rotations import WaveRotationUnsupportedError
from .subpass_inputs import SubpassInputUnsupportedError
from .tessellation_patches import TessellationPatchUnsupportedError
from .texture_operands import (
    TextureOperandError,
    TextureOperandUnsupportedError,
    check_texture_operands,
    register_texture_operand_target,
)
from .tuple_fields import TupleFieldUnsupportedError
from .type_aliases import TypeAliasUnsupportedError
from .union_word_views import UnionWordViewError
from .unsized_arrays import (
    StorageBufferParameterUnsupportedError,
    UnsizedArrayUnsupportedError,
)
from .untyped_declarations import UntypedDeclarationError
from .vertex_input_positions import VertexInputPositionUnsupportedError
from .void_casts import VoidCastError
from .void_values import VoidValueError
from .warp import CudaWarpIntrinsicUnsupportedError
from .work_graph_nodes import WorkGraphNodeError, WorkGraphUnsupportedError
from .workgroup_collectives import WorkgroupCollectiveError
from .workgroup_uniform_load import WorkgroupUniformLoadError

__all__ = [
    "EnumInitializerError",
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
    "NestedStageInterfaceError",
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
    "WalkedArrayError",
    "WrittenCallError",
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
    "UntypedDeclarationError",
    "VectorElementTypeError",
    "VoidCastError",
    "VoidValueError",
    "apply_rule_carrying",
    "check_crossgl_program",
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
    declared_families: frozenset = frozenset()
    words: ProgramWords = None

    def count(self, family):
        self.annotated[family] = self.annotated.get(family, 0) + 1

    def may_use(self, names) -> bool:
        """Whether the program held one of ``names`` before the first pass; true when its words were not read."""
        return self.words is None or self.words.any_of(names)

    def add_names(self, names) -> None:
        """Let the later passes know that a pass has written ``names`` into the program."""
        if self.words is not None:
            self.words = ProgramWords(self.words.words | set(names))

    def may_use_part(self, *parts) -> bool:
        """Whether a word of the program contained one of the lower-case ``parts``, as :meth:`may_use`."""
        return self.words is None or self.words.any_containing(*parts)

    def to_json(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "annotated": dict(sorted(self.annotated.items())),
            "discharged": dict(sorted(self.discharged.items())),
            "unresolved": self.unresolved,
            "configurations": sorted(self.configurations),
        }


def _report(program, source, target):
    report = RuleReport(source=str(source or ""), target=str(target or ""))
    report.declared_families = take_declared_families(program, report.target)
    report.words = program_words(program)
    return report


def check_crossgl_program(program, *, target="cgl") -> None:
    """Run the same declaration and value checks as translation, without a generator."""
    from .declared_identifiers import refuse_recorded_undeclared_identifier
    from .passes import names
    from .value_checks import check_values

    report = _report(program, "cgl", target)
    names.run(program, report)
    refuse_recorded_undeclared_identifier(program)
    check_values(program, report)


def apply_rule_carrying(
    program, source, target, entry_point=None, *, word_retry=None
) -> RuleReport:
    """Annotate ``program`` (a CrossGL ``ShaderNode``) with ``source``'s rules and lower them for ``target``.

    The passes run in the groups of :mod:`.passes`; each describes itself in its own module. The AST is rewritten in
    place. A pass raises a :class:`~crosstl.translator.diagnostics.TranslationDiagnostic` for a construct ``target``
    cannot express: :class:`RuleInexpressibleError` for a rule, :class:`HalfFloatUnsupportedError` for a binary16
    construct, and so on. The report's JSON form is also stored in ``program.annotations["rule_carrying"]``.
    ``entry_point`` names the entry a translation selects, or the sequence of entries it writes one artifact each
    for: the undeclared-name checks then skip the functions no such entry reaches (:mod:`.declared_types`).
    A batch may pass a :class:`.word_view_fallback.WordViewRetry` as ``word_retry`` to retain the result of the groups
    shared between its typed and word-backed layouts.
    """
    report = _report(program, source, target)
    entry_point = entry_name(program, entry_point)
    annotations = getattr(program, "annotations", None)
    if isinstance(annotations, dict) and report.source:
        annotations[KEEPS_NARROW_TYPES] = report.source not in PROMOTING_SOURCES
    return _carry_groups(program, report, entry_point, GROUPS, word_retry)


def _carry_groups(program, report, entry_point, groups, word_retry=None):
    for group in groups:
        # The stage group is the first to read a requested word layout.
        if word_retry is not None and group is stages:
            word_retry.remember(program, report, entry_point)
        group.run(program, report, entry_point)
    # A pass can have replaced them.
    annotations = getattr(program, "annotations", None)
    if isinstance(annotations, dict):
        annotations["rule_carrying"] = report.to_json()
    return report
