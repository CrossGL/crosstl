"""CrossGL-to-Rust code generator."""

import copy
import re

from ..ast import (
    ArrayNode,
    EnumNode,
    ExpressionStatementNode,
    FunctionNode,
    ReturnNode,
    StructNode,
)
from ..explicit_specializations import explicit_specialization_refusals
from ..refusals import RustRefusal
from ..semantics.byte_address_buffers import lower_byte_address_buffers
from ..unhandled import UNHANDLED
from .c_reference_parameters import is_output_parameter
from .cooperative_matrix_refusals import refuse_cooperative_matrices
from .hlsl_entry_arguments import separate_entry_argument_names
from .lowering_refusals import LoweringRefusalMixin
from .output_assignment import is_assigned_first
from .precise_evaluation import refuse_precise_evaluation
from .reference_aliases import lower_rust_reference_aliases
from .rust_builtin_result_types import RustBuiltinResultTypeMixin
from .rust_callables import RustCallableMixin
from .rust_constant_overflow import rust_constant_overflow_attribute
from .rust_exact_lookups import (
    rust_generic_template_reason,
    rust_operator,
    rust_unmapped_semantic_reason,
)
from .rust_expressions import RustExpressionMixin
from .rust_function_signatures import RustFunctionSignatureMixin
from .rust_global_declarations import RustGlobalDeclarationMixin
from .rust_gpu_constant_blocks import lower_rust_gpu_constant_blocks
from .rust_gpu_constants import rust_integer_constants
from .rust_gpu_debug_printf import add_rust_debug_printf_feature
from .rust_gpu_double_words import add_double_word_functions
from .rust_gpu_entry_buffers import normalize_rust_gpu_buffers
from .rust_gpu_geometry import (
    GEOMETRY_STAGE,
    plan_rust_geometry_interface,
    refuse_rust_geometry_entry,
    rust_geometry_stage_attribute,
)
from .rust_gpu_images import (
    add_rust_gpu_image_imports,
    formatless_image_type,
    prepare_rust_gpu_images,
    rust_gpu_image_result_type,
)
from .rust_gpu_interface import RUST_GPU_PRELUDE
from .rust_gpu_math_calls import rust_gpu_math_result_type
from .rust_gpu_mesh import (
    MESH_STAGES,
    lower_rust_mesh_stages,
    rust_mesh_stage_attribute,
    task_payload_statements,
)
from .rust_gpu_optix import lower_rust_optix_reports
from .rust_gpu_per_vertex import lower_per_vertex_builtins
from .rust_gpu_ray_queries import (
    add_rust_gpu_ray_query_imports,
    prepare_rust_gpu_ray_queries,
    register_rust_gpu_ray_query_parameter,
)
from .rust_gpu_ray_stages import (
    RAY_STAGES,
    lower_rust_ray_stages,
    rust_ray_stage_attribute,
)
from .rust_gpu_slice_length import RustGpuSliceLengthMixin
from .rust_gpu_spec_constants import spec_constant_infos
from .rust_gpu_spelling import glam_spelling
from .rust_gpu_stage_io import GRAPHICS_STAGES, RustGpuStageIoMixin
from .rust_gpu_storage import PADDED_ELEMENTS, RustGpuPaddedSliceMixin
from .rust_gpu_subgroups import rewrite_rust_gpu_lane_queries
from .rust_gpu_subset import (
    program_stage_names,
    refuse_host_only_rust,
    refuse_outside_rust_gpu_subset,
)
from .rust_gpu_tessellation import (
    TESSELLATION_STAGES,
    lower_rust_tessellation_program,
    plan_rust_tessellation_interface,
    refuse_rust_tessellation_entry,
    rust_tessellation_stage_attribute,
)
from .rust_gpu_workgroup_size import RustWorkgroupSizeMixin
from .rust_leading_type_arguments import split_rust_leading_type_arguments
from .rust_literal_casts import type_negative_literal_casts
from .rust_match_lowering import RustMatchMixin
from .rust_matrix_arithmetic import RustMatrixArithmeticMixin
from .rust_memory_atomics import rust_memory_atomic_result_type
from .rust_narrow_integers import RUST_EXACT_WIDTH_INTEGER_TYPES
from .rust_operators import RustOperatorMixin
from .rust_output_parameters import RustOutputParameterMixin
from .rust_precise_arithmetic import (
    lower_rust_precise_arithmetic,
    rust_precise_function,
)
from .rust_program_analysis import RustProgramAnalysisMixin
from .rust_rectangular_matrices import rectangular_matrix_definitions
from .rust_refusals import RustLoweringRefused
from .rust_resource_attributes import RustResourceAttributeMixin
from .rust_resource_bindings import free_identifier_names, referenced_identifier_names
from .rust_resource_calls import RustResourceCallMixin
from .rust_result_types import RustResultTypeMixin
from .rust_return_values import RustReturnValueMixin
from .rust_stage_contracts import RustStageContractMixin
from .rust_statements import RustStatementMixin
from .rust_switch_lowering import RustSwitchLoweringMixin
from .rust_tables import (
    RUST_FUNCTION_MAP,
    RUST_SEMANTIC_MAP,
    RUST_SYNC_MAP,
    RUST_WAVE_OP_MAP,
)
from .rust_type_definitions import RustTypeDefinitionMixin
from .rust_values import RustValueMixin
from .rust_vector_elements import RustVectorElementMixin
from .rust_vector_types import EXTRA_VECTOR_TYPES, vector_definitions
from .rust_workgroup_references import RustWorkgroupReferenceMixin
from .sampler_pairs import canonicalize_separate_textures
from .spirv_union_storage import lower_union_storage
from .stage_utils import normalize_stage_name


def tail_expression_as_return(statements):
    """``statements`` with a trailing tail expression (``value`` without ``;``) written as ``return value;``."""
    statements = list(statements or [])
    if statements and isinstance(statements[-1], ExpressionStatementNode):
        if getattr(statements[-1], "is_tail_expression", False):
            statements[-1] = ReturnNode(statements[-1].expression)
    return statements


class RustCodeGen(
    RustStageContractMixin,
    RustProgramAnalysisMixin,
    RustTypeDefinitionMixin,
    RustGlobalDeclarationMixin,
    RustFunctionSignatureMixin,
    RustStatementMixin,
    RustSwitchLoweringMixin,
    RustMatchMixin,
    RustReturnValueMixin,
    RustOperatorMixin,
    RustMatrixArithmeticMixin,
    RustExpressionMixin,
    RustResourceCallMixin,
    RustCallableMixin,
    RustValueMixin,
    RustResultTypeMixin,
    RustResourceAttributeMixin,
    RustOutputParameterMixin,
    RustGpuPaddedSliceMixin,
    RustGpuSliceLengthMixin,
    RustGpuStageIoMixin,
    LoweringRefusalMixin,
    RustBuiltinResultTypeMixin,
    RustWorkgroupReferenceMixin,
    RustVectorElementMixin,
    RustWorkgroupSizeMixin,
):
    """Emit rust-gpu shader crates from the shared CrossGL AST."""

    LOWERING_REFUSAL_TYPE = RustLoweringRefused

    def __init__(self):
        """Initialize Rust type maps and expression-generation state."""
        self.current_shader = None
        self.current_shader_type = None
        self.type_mapping = {
            # Scalar Types
            "void": "()",
            "i8": "i8",
            "u8": "u8",
            "i16": "i16",
            "u16": "u16",
            "int": "i32",
            "short": "i16",
            "long": "i64",
            "int64_t": "i64",
            "uint": "u32",
            "uint64_t": "u64",
            "ushort": "u16",
            "ulong": "u64",
            "float": "f32",
            "double": "f64",
            "half": "f16",
            "float16": "f16",
            "float16_t": "f16",
            "f16": "f16",
            "bool": "bool",
            **RUST_EXACT_WIDTH_INTEGER_TYPES,
            "string": "&'static str",
            "str": "&'static str",
            # CrossGL char is a signed 8-bit integer; Rust's char is a Unicode scalar value.
            "char": "i8",
            # Vector Types (using GPU-style vector types)
            **EXTRA_VECTOR_TYPES,
            "vec2<f32>": "Vec2<f32>",
            "vec3<f32>": "Vec3<f32>",
            "vec4<f32>": "Vec4<f32>",
            "vec2<f64>": "Vec2<f64>",
            "vec3<f64>": "Vec3<f64>",
            "vec4<f64>": "Vec4<f64>",
            "vec2<i32>": "Vec2<i32>",
            "vec3<i32>": "Vec3<i32>",
            "vec4<i32>": "Vec4<i32>",
            "vec2<u32>": "Vec2<u32>",
            "vec3<u32>": "Vec3<u32>",
            "vec4<u32>": "Vec4<u32>",
            "vec2<bool>": "Vec2<bool>",
            "vec3<bool>": "Vec3<bool>",
            "vec4<bool>": "Vec4<bool>",
            "vec2": "Vec2<f32>",
            "vec3": "Vec3<f32>",
            "vec4": "Vec4<f32>",
            "ivec2": "Vec2<i32>",
            "ivec3": "Vec3<i32>",
            "ivec4": "Vec4<i32>",
            "uvec2": "Vec2<u32>",
            "uvec3": "Vec3<u32>",
            "uvec4": "Vec4<u32>",
            "dvec2": "Vec2<f64>",
            "dvec3": "Vec3<f64>",
            "dvec4": "Vec4<f64>",
            "bvec2": "Vec2<bool>",
            "bvec3": "Vec3<bool>",
            "bvec4": "Vec4<bool>",
            "bool2": "Vec2<bool>",
            "bool3": "Vec3<bool>",
            "bool4": "Vec4<bool>",
            "float2": "Vec2<f32>",
            "float3": "Vec3<f32>",
            "float4": "Vec4<f32>",
            "int2": "Vec2<i32>",
            "int3": "Vec3<i32>",
            "int4": "Vec4<i32>",
            "uint2": "Vec2<u32>",
            "uint3": "Vec3<u32>",
            "uint4": "Vec4<u32>",
            # Matrix Types
            "mat2": "Mat2<f32>",
            "mat3": "Mat3<f32>",
            "mat4": "Mat4<f32>",
            "mat2x2": "Mat2<f32>",
            "mat2x3": "Mat2x3<f32>",
            "mat2x4": "Mat2x4<f32>",
            "mat3x2": "Mat3x2<f32>",
            "mat3x3": "Mat3<f32>",
            "mat3x4": "Mat3x4<f32>",
            "mat4x2": "Mat4x2<f32>",
            "mat4x3": "Mat4x3<f32>",
            "mat4x4": "Mat4<f32>",
            "dmat2": "Mat2<f64>",
            "dmat3": "Mat3<f64>",
            "dmat4": "Mat4<f64>",
            "dmat2x2": "Mat2<f64>",
            "dmat2x3": "Mat2x3<f64>",
            "dmat2x4": "Mat2x4<f64>",
            "dmat3x2": "Mat3x2<f64>",
            "dmat3x3": "Mat3<f64>",
            "dmat3x4": "Mat3x4<f64>",
            "dmat4x2": "Mat4x2<f64>",
            "dmat4x3": "Mat4x3<f64>",
            "dmat4x4": "Mat4<f64>",
            # Texture Types
            "sampler1D": "Texture1D<f32>",
            "isampler1D": "Texture1D<i32>",
            "usampler1D": "Texture1D<u32>",
            "sampler1DArray": "Texture1DArray<f32>",
            "isampler1DArray": "Texture1DArray<i32>",
            "usampler1DArray": "Texture1DArray<u32>",
            "sampler2D": "Texture2D<f32>",
            "isampler2D": "Texture2D<i32>",
            "usampler2D": "Texture2D<u32>",
            "sampler2DArray": "Texture2DArray<f32>",
            "isampler2DArray": "Texture2DArray<i32>",
            "usampler2DArray": "Texture2DArray<u32>",
            "sampler3D": "Texture3D<f32>",
            "isampler3D": "Texture3D<i32>",
            "usampler3D": "Texture3D<u32>",
            "samplerCube": "TextureCube<f32>",
            "isamplerCube": "TextureCube<i32>",
            "usamplerCube": "TextureCube<u32>",
            "samplerCubeArray": "TextureCubeArray<f32>",
            "isamplerCubeArray": "TextureCubeArray<i32>",
            "usamplerCubeArray": "TextureCubeArray<u32>",
            "sampler2DMS": "Texture2DMS<f32>",
            "isampler2DMS": "Texture2DMS<i32>",
            "usampler2DMS": "Texture2DMS<u32>",
            "sampler2DMSArray": "Texture2DMSArray<f32>",
            "isampler2DMSArray": "Texture2DMSArray<i32>",
            "usampler2DMSArray": "Texture2DMSArray<u32>",
            "sampler2DShadow": "DepthTexture2D<f32>",
            "sampler2DArrayShadow": "DepthTexture2DArray<f32>",
            "samplerCubeShadow": "DepthTextureCube<f32>",
            "samplerCubeArrayShadow": "DepthTextureCubeArray<f32>",
            "sampler": "Sampler",
            "comparison_sampler": "Sampler",
            "SamplerState": "Sampler",
            "SamplerComparisonState": "Sampler",
            "Texture1D": "Texture1D<f32>",
            "Texture1DArray": "Texture1DArray<f32>",
            "Texture2D": "Texture2D<f32>",
            "Texture2DArray": "Texture2DArray<f32>",
            "Texture3D": "Texture3D<f32>",
            "TextureCube": "TextureCube<f32>",
            "TextureCubeArray": "TextureCubeArray<f32>",
            "Texture2DMS": "Texture2DMS<f32>",
            "Texture2DMSArray": "Texture2DMSArray<f32>",
            "Texture2DShadow": "DepthTexture2D<f32>",
            "Texture2DArrayShadow": "DepthTexture2DArray<f32>",
            "TextureCubeShadow": "DepthTextureCube<f32>",
            "TextureCubeArrayShadow": "DepthTextureCubeArray<f32>",
            "image1D": "Image1D<Vec4<f32>>",
            "image1DArray": "Image1DArray<Vec4<f32>>",
            "image2D": "Image2D<Vec4<f32>>",
            "image3D": "Image3D<Vec4<f32>>",
            "imageCube": "ImageCube<Vec4<f32>>",
            "image2DArray": "Image2DArray<Vec4<f32>>",
            "image2DMS": "Image2DMS<Vec4<f32>>",
            "image2DMSArray": "Image2DMSArray<Vec4<f32>>",
            "iimage1D": "Image1D<Vec4<i32>>",
            "iimage1DArray": "Image1DArray<Vec4<i32>>",
            "iimage2D": "Image2D<Vec4<i32>>",
            "iimage3D": "Image3D<Vec4<i32>>",
            "iimage2DArray": "Image2DArray<Vec4<i32>>",
            "iimage2DMS": "Image2DMS<Vec4<i32>>",
            "iimage2DMSArray": "Image2DMSArray<Vec4<i32>>",
            "uimage1D": "Image1D<Vec4<u32>>",
            "uimage1DArray": "Image1DArray<Vec4<u32>>",
            "uimage2D": "Image2D<Vec4<u32>>",
            "uimage3D": "Image3D<Vec4<u32>>",
            "uimage2DArray": "Image2DArray<Vec4<u32>>",
            "uimage2DMS": "Image2DMS<Vec4<u32>>",
            "uimage2DMSArray": "Image2DMSArray<Vec4<u32>>",
            "StructuredBuffer": "StructuredBuffer",
            "RWStructuredBuffer": "RWStructuredBuffer",
            "AppendStructuredBuffer": "AppendStructuredBuffer",
            "ConsumeStructuredBuffer": "ConsumeStructuredBuffer",
            "ByteAddressBuffer": "ByteAddressBuffer",
            "RWByteAddressBuffer": "RwByteAddressBuffer",
            "PointStream": "CglRustPointStream",
            "LineStream": "CglRustLineStream",
            "TriangleStream": "CglRustTriangleStream",
            "InputPatch": "CglRustInputPatch",
            "OutputPatch": "CglRustOutputPatch",
            "accelerationStructureEXT": "RayTracingAccelerationStructure",
            "AccelerationStructure": "RayTracingAccelerationStructure",
            "acceleration_structure": "RayTracingAccelerationStructure",
            "RaytracingAccelerationStructure": "RayTracingAccelerationStructure",
            "RayTracingAccelerationStructure": "RayTracingAccelerationStructure",
            "RayDesc": "RayDesc",
            "RayQuery": "RayQuery",
            "BuiltInTriangleIntersectionAttributes": (
                "BuiltInTriangleIntersectionAttributes"
            ),
        }

        self.semantic_map = dict(RUST_SEMANTIC_MAP)

        self.function_map = dict(RUST_FUNCTION_MAP)
        self.wave_op_map = dict(RUST_WAVE_OP_MAP)
        self.sync_map = dict(RUST_SYNC_MAP)
        self.variable_types = {}
        self.local_variable_names = set()
        self.acceleration_locals = None
        self.lazy_static_names = set()
        self.glsl_buffer_block_accesses = {}
        self.glsl_buffer_block_layouts = {}
        self.rust_resource_binding_cursors = {}
        self.rust_used_resource_bindings = {}
        self.rust_split_blocks = frozenset()
        self.rust_emitted_binding_cursors = {}
        self.rust_used_emitted_bindings = set()
        self.rust_emitted_binding_by_node = {}
        self.rust_resource_binding_infos = {}
        self.rust_entry_resource_params_by_function_id = {}
        self.rust_promoted_resource_node_ids = set()
        self.rust_referenced_names = frozenset()
        self.rust_free_names = frozenset()
        self.rust_resource_capture_params = {}
        self.rust_spec_constant_infos = {}
        self.rust_entry_resource_infos = {}
        self.rust_stage_values = {}
        self.rust_geometry_modes = []
        self.rust_ray_modes = {}
        self.rust_tessellation_modes = {}
        self.rust_mesh_modes = {}
        self.struct_member_types = {}
        self.struct_member_semantics = {}
        self.struct_generic_params = {}
        self.static_variable_names = set()
        self.static_symbol_names = {}
        self.runtime_type_collisions = set()
        self.current_return_type = None
        self.current_shader_type = None
        self.do_while_contexts = []
        self.for_contexts = []
        self.switch_contexts = []
        self.loop_labels = []
        self.loop_label_counter = 0
        self.loop_depth = 0
        self.do_while_counter = 0
        self.user_function_names = set()
        self.user_function_nodes = {}
        self.user_function_return_types = {}
        self.user_function_param_types = {}
        self.user_function_generic_constraint_cache = {}
        self.active_generic_constraint_functions = set()
        self.rust_function_capture_params = {}
        self.current_generic_param_names = set()
        self.current_function_generic_constraints = {}
        self.trait_methods = {}
        self.enum_variant_names = {}
        self.enum_variant_field_types = {}
        self.enum_variant_payload_type_map = {}
        self.enum_generic_params = {}
        self.enum_nodes_by_name = {}
        self.non_copy_type_names = set()
        self.current_mutated_names = set()
        self.required_generic_math_traits = set()
        self.swizzle_temp_counter = 0
        self.vector_arg_temp_counter = 0
        self.matrix_arg_temp_counter = 0
        self.lambda_capture_temp_counter = 0
        self.assignment_lhs_depth = 0
        self.member_object_depth = 0
        self.array_object_depth = 0
        self.return_move_blocked_roots = set()
        self.lambda_capture_alias_stack = []
        self.lambda_capture_place_alias_stack = []
        self.force_move_lambda_depth = 0
        self.nested_lambda_capture_preclone_depth = 0

    def generate(self, ast):
        """Generate complete Rust-like shader source for a CrossGL AST.

        A construct with no Rust lowering is recorded as a refusal while generation continues, and the program is
        then refused as a whole with every reason listed (:class:`RustLoweringRefused`).
        """
        # Rust GPU images are separate from their samplers: a separate CrossGL texture is the same image.
        refuse_cooperative_matrices(ast, label="Rust", target="rust")
        ast = lower_rust_reference_aliases(ast)
        ast = lower_rust_precise_arithmetic(ast)
        refuse_precise_evaluation(ast, label="Rust", target="rust")
        # A @union_layout structure keeps one storage word its members reinterpret, as in SPIR-V output; a view
        # the words cannot express is refused typed instead of written with separate member storage.
        ast = lower_union_storage(ast, "rust")
        if program_stage_names(ast) & (MESH_STAGES | set(RAY_STAGES)):
            # The mesh and ray tracing lowerings rewrite the entry points they write (rust_gpu_mesh,
            # rust_gpu_ray_stages), so they work on a copy.
            ast = copy.deepcopy(ast)
        # HLSL-style hull and domain stages take GLSL's form, which rust-gpu entry points declare (on a copy).
        ast = lower_rust_tessellation_program(ast)
        ast = lower_per_vertex_builtins(ast, program_stage_names(ast))
        ast = canonicalize_separate_textures(ast)
        rewrite_rust_gpu_lane_queries(ast)
        self.rust_current_program = ast
        code = self.refusals.run(self.generate_program, ast)
        code = glam_spelling(type_negative_literal_casts(code))
        return code + rectangular_matrix_definitions(code) + vector_definitions(code)

    def generate_program(self, ast):
        """Render the Rust program; refusals recorded on the way are raised by :meth:`generate`."""
        self.validate_supported_stage_types(ast)
        split_rust_leading_type_arguments(ast)
        # rust-gpu binds a byte-address buffer as the slice of 32-bit words it is (spirv-std's
        # ByteAddressableBuffer views the same slice), so its accesses become word accesses.
        ast = lower_byte_address_buffers(ast, self.refuse_lowering)
        ast = separate_entry_argument_names(ast)
        normalize_rust_gpu_buffers(self, ast)
        ast = prepare_rust_gpu_images(self, ast)
        lower_rust_gpu_constant_blocks(self, ast)
        prepare_rust_gpu_ray_queries(self, ast)
        lower_rust_optix_reports(self, ast)
        explicit_specialization_refusals(self, ast, "Rust")
        self.rust_referenced_names = referenced_identifier_names(ast)
        self.rust_free_names = free_identifier_names(ast)
        self.struct_member_types = {}
        self.collect_rust_gpu_struct_nodes(ast)
        self.rust_stage_values = {}
        plan_rust_geometry_interface(self, ast, self.rust_gpu_program_stages)
        plan_rust_tessellation_interface(self, ast, self.rust_gpu_program_stages)
        lower_rust_mesh_stages(self, ast)
        lower_rust_ray_stages(self, ast)
        refuse_outside_rust_gpu_subset(self, ast)
        self.variable_types = {}
        self.local_variable_names = set()
        self.acceleration_locals = None
        self.lazy_static_names = set()
        self.glsl_buffer_block_accesses = {}
        self.glsl_buffer_block_layouts = {}
        self.rust_resource_binding_cursors = {}
        self.rust_used_resource_bindings = {}
        self.rust_split_blocks = frozenset()
        self.rust_emitted_binding_cursors = {}
        self.rust_used_emitted_bindings = set()
        self.rust_emitted_binding_by_node = {}
        self.rust_resource_binding_infos = {}
        self.rust_entry_resource_params_by_function_id = {}
        self.rust_promoted_resource_node_ids = set()
        self.struct_member_types = {}
        self.struct_member_semantics = {}
        self.struct_generic_params = {}
        self.rust_spec_constant_infos = spec_constant_infos(self, ast)
        self.static_variable_names = self.collect_static_variable_names(ast)
        self.static_symbol_names = self.build_static_symbol_names(
            self.static_variable_names
        )
        self.runtime_type_collisions = self.collect_runtime_type_collisions(ast)
        self.current_return_type = None
        self.do_while_contexts = []
        self.for_contexts = []
        self.switch_contexts = []
        self.loop_labels = []
        self.loop_label_counter = 0
        self.loop_depth = 0
        self.do_while_counter = 0
        self.user_function_names = self.collect_user_function_names(ast)
        self.user_function_nodes = self.collect_user_function_nodes(ast)
        self.user_function_return_types = self.collect_user_function_return_types(ast)
        self.user_function_param_types = self.collect_user_function_param_types(ast)
        self.user_function_generic_constraint_cache = {}
        self.active_generic_constraint_functions = set()
        self.rust_function_capture_params = {}
        self.current_generic_param_names = set()
        self.current_function_generic_constraints = {}
        self.trait_methods = self.collect_trait_methods(ast)
        self.enum_variant_names = self.collect_enum_variant_names(ast)
        self.enum_variant_field_types = self.collect_enum_variant_field_types(ast)
        self.enum_variant_payload_type_map = self.collect_enum_variant_payload_type_map(
            ast
        )
        self.enum_generic_params = self.collect_enum_generic_params(ast)
        self.enum_nodes_by_name = self.collect_enum_nodes_by_name(ast)
        self.non_copy_type_names = self.collect_non_copy_type_names(ast)
        self.register_constant_types(ast)
        self.rust_integer_constant_values = rust_integer_constants(ast)
        self.current_mutated_names = set()
        self.required_generic_math_traits = set()
        self.swizzle_temp_counter = 0
        self.vector_arg_temp_counter = 0
        self.matrix_arg_temp_counter = 0
        self.lambda_capture_temp_counter = 0
        self.assignment_lhs_depth = 0
        self.member_object_depth = 0
        self.array_object_depth = 0
        self.return_move_blocked_roots = set()
        self.lambda_capture_alias_stack = []
        self.lambda_capture_place_alias_stack = []
        self.force_move_lambda_depth = 0
        self.nested_lambda_capture_preclone_depth = 0
        self.rust_referenced_names = referenced_identifier_names(ast)
        self.rust_free_names = free_identifier_names(ast)
        self.reserve_explicit_rust_resource_bindings(ast)
        self.rust_entry_resource_params_by_function_id = (
            self.collect_rust_entry_resource_params(ast)
        )
        self.rust_promoted_resource_node_ids = {
            id(info["node"])
            for params in self.rust_entry_resource_params_by_function_id.values()
            for info in params
        } | {
            id(self.rust_entry_resource_infos[param.name]["node"])
            for params in self.rust_resource_capture_params.values()
            for param in params
        }
        self.rust_function_capture_params = {
            name: list(params)
            for name, params in self.rust_resource_capture_params.items()
        }
        code = RUST_GPU_PRELUDE

        structs = getattr(ast, "structs", [])
        for node in structs:
            if isinstance(node, StructNode):
                if getattr(node, "is_trait", False):
                    code += self.generate_trait(node)
                else:
                    code += self.generate_struct(node)
            elif isinstance(node, EnumNode):
                code += self.generate_enum(node)

        code += self.generate_constant_declarations(ast)

        emitted_static_names = set()
        global_vars = getattr(ast, "global_variables", [])
        for node in global_vars:
            if self.is_rust_gpu_interface_declaration(node):
                self.register_variable_type(
                    node.name, self.rust_variable_source_type(node), scope="static"
                )
                emitted_static_names.add(node.name)
            elif self.is_promoted_rust_entry_resource(node):
                var_type = self.rust_variable_source_type(node)
                self.register_glsl_buffer_block_metadata(node)
                self.register_variable_type(node.name, var_type, scope="static")
                code += self.rust_resource_metadata_comment(node, var_type)
                emitted_static_names.add(node.name)
            elif isinstance(node, ArrayNode):
                code += self.generate_global_array_declaration(node)
                emitted_static_names.add(node.name)
            else:
                code += self.generate_variable_static_declaration(node)
                emitted_static_names.add(node.name)

        cbuffers = self.get_cbuffer_nodes(ast)
        if cbuffers:
            code += "// Constant Buffers\n"
            code += self.generate_cbuffers(ast)

        functions = getattr(ast, "functions", [])
        for func in functions:
            # Handle both old and new AST function structures
            if hasattr(func, "qualifiers") and func.qualifiers:
                qualifier = func.qualifiers[0] if func.qualifiers else None
            else:
                qualifier = getattr(func, "qualifier", None)
            qualifier_name = normalize_stage_name(qualifier)

            if qualifier_name == "vertex":
                code += "// Vertex Shader\n"
                code += self.generate_function(func, shader_type="vertex")
            elif qualifier_name == "fragment":
                code += "// Fragment Shader\n"
                code += self.generate_function(func, shader_type="fragment")
            elif qualifier_name == "compute":
                code += "// Compute Shader\n"
                code += self.generate_function(func, shader_type="compute")
            elif qualifier_name == "geometry":
                code += "// Geometry Shader\n"
                code += self.generate_function(func, shader_type="geometry")
            elif qualifier_name == "tessellation_control":
                code += "// Tessellation Control Shader\n"
                code += self.generate_function(
                    func,
                    shader_type="tessellation_control",
                    function_name=self.rust_stage_entry_function_name(
                        qualifier_name, func
                    ),
                )
            elif qualifier_name == "tessellation_evaluation":
                code += "// Tessellation Evaluation Shader\n"
                code += self.generate_function(
                    func,
                    shader_type="tessellation_evaluation",
                    function_name=self.rust_stage_entry_function_name(
                        qualifier_name, func
                    ),
                )
            elif qualifier_name in self.rust_mesh_stage_names():
                code += f"// {qualifier_name.title()} Shader\n"
                code += self.generate_function(
                    func,
                    shader_type=qualifier_name,
                    function_name=self.rust_stage_entry_function_name(
                        qualifier_name, func
                    ),
                )
            else:
                code += self.generate_function(
                    func,
                    extra_params=self.rust_function_capture_params.get(
                        getattr(func, "name", None)
                    ),
                )

        # Handle shader stages (new AST structure)
        if hasattr(ast, "stages") and ast.stages:
            stage_entry_name_counts = self.stage_entry_name_counts(ast.stages)
            for stage_type, stage in ast.stages.items():
                for struct in getattr(stage, "local_structs", []) or []:
                    code += self.generate_struct(struct)

                saved_variable_types = self.variable_types.copy()
                for variable in getattr(stage, "local_variables", []) or []:
                    if self.is_rust_shared_variable(variable):
                        continue
                    if variable.name in self.rust_spec_constant_infos:
                        continue
                    self.register_variable_type(
                        variable.name,
                        self.get_variable_type(variable),
                        scope="static",
                    )
                    if variable.name in emitted_static_names:
                        continue
                    if self.is_rust_gpu_interface_declaration(variable):
                        pass
                    elif self.is_promoted_rust_entry_resource(variable):
                        var_type = self.rust_variable_source_type(variable)
                        self.register_glsl_buffer_block_metadata(variable)
                        code += self.rust_resource_metadata_comment(variable, var_type)
                    else:
                        code += self.generate_variable_static_declaration(variable)
                    emitted_static_names.add(variable.name)

                local_captures = {}
                if hasattr(stage, "entry_point"):
                    stage_name = str(stage_type).split(".")[-1].lower()
                    function_name = self.stage_entry_function_name(
                        stage_name,
                        stage.entry_point,
                        stage_entry_name_counts,
                    )
                    local_captures = self.collect_stage_local_function_captures(stage)
                    for captured_name, captured in local_captures.items():
                        self.rust_function_capture_params[captured_name] = list(
                            captured
                        ) + self.rust_resource_capture_params.get(captured_name, [])
                    code += f"// {stage_name.title()} Shader\n"
                    code += self.generate_function(
                        stage.entry_point,
                        shader_type=stage_name,
                        function_name=function_name,
                        stage_node=stage,
                    )
                if hasattr(stage, "local_functions"):
                    for func in stage.local_functions:
                        code += self.generate_function(
                            func,
                            extra_params=self.rust_function_capture_params.get(
                                getattr(func, "name", None), []
                            ),
                        )
                for captured_name in local_captures:
                    self.rust_function_capture_params.pop(captured_name, None)
                    if captured_name in self.rust_resource_capture_params:
                        self.rust_function_capture_params[captured_name] = list(
                            self.rust_resource_capture_params[captured_name]
                        )

                self.variable_types = saved_variable_types

        code += self.generate_required_generic_math_traits()
        refuse_host_only_rust(self, code)
        code = add_rust_gpu_image_imports(add_double_word_functions(code))
        code = add_rust_gpu_ray_query_imports(code)
        code = add_rust_debug_printf_feature(code)
        if re.search(r"\bf16\b", code):
            # f16 is a nightly primitive type, which rust-gpu's toolchain enables per crate.
            code = code.replace("#![no_std]\n", "#![no_std]\n#![feature(f16)]\n", 1)
        return code

    def rust_stage_attribute_arguments(self, func, attribute_name):
        """Return arguments for a Rust-relevant stage control attribute."""
        expected = str(attribute_name).strip().lower().replace("-", "_")
        for attr in getattr(func, "attributes", []) or []:
            attr_name = getattr(attr, "name", None)
            if attr_name is None:
                continue
            normalized = str(attr_name).strip().lower().replace("-", "_")
            if normalized == expected:
                return self.attribute_arguments(attr)
        return []

    def is_rust_shader_pod_value_type(self, rust_type):
        rust_type = self.unqualify_runtime_type_name(rust_type)
        return str(rust_type).startswith(
            (
                "Vec2<",
                "Vec3<",
                "Vec4<",
                "Mat2<",
                "Mat3<",
                "Mat4<",
                "Mat2x",
                "Mat3x",
                "Mat4x",
            )
        ) and str(rust_type).endswith(">")

    def fragment_output_declaration(self, body, output, indent, lifetime):
        """The variable that holds a fragment function's ``out`` parameter, with a value if a path assigns none."""
        parameter, output_type, _semantic = output
        name = getattr(parameter, "name", None)
        self.register_variable_type(name, output_type, scope="local")
        mapped = self.map_type_with_lifetime(output_type, lifetime)
        value = None
        if not is_assigned_first(getattr(body, "statements", body), name):
            value = self.local_value_default_initializer(mapped)
        return (
            f"{'  ' * (indent + 1)}let mut {self.rust_identifier(name)}: {mapped}"
            f"{'' if value is None else f' = {value}'};\n"
        )

    def generate_function(
        self,
        func,
        indent=0,
        shader_type=None,
        function_name=None,
        stage_node=None,
        extra_params=None,
    ):
        """Render one CrossGL function or shader entry point as Rust code."""
        precise = rust_precise_function(self, func)
        if precise or self.is_function_prototype(func):
            return precise or ""

        code = rust_constant_overflow_attribute(func)
        code += "  " * indent
        saved_variable_types = self.variable_types.copy()
        saved_local_variable_names = self.local_variable_names.copy()
        saved_acceleration_locals = self.acceleration_locals
        saved_glsl_buffer_block_accesses = self.glsl_buffer_block_accesses.copy()
        saved_glsl_buffer_block_layouts = self.glsl_buffer_block_layouts.copy()
        self.local_variable_names = set()
        self.acceleration_locals = None
        saved_return_type = self.current_return_type
        saved_shader_type = self.current_shader_type
        saved_generic_param_names = self.current_generic_param_names
        saved_function_generic_constraints = self.current_function_generic_constraints
        saved_mutated_names = self.current_mutated_names
        saved_output_parameters = self.current_rust_output_parameters
        saved_stage_outputs = self.current_rust_stage_outputs
        self.current_rust_output_parameters = []
        self.current_rust_stage_outputs = []
        self.current_generic_param_names = set(self.generic_param_names(func))
        self.current_shader_type = shader_type
        self.current_function_name = getattr(func, "name", None)
        param_list = list(getattr(func, "parameters", getattr(func, "params", [])))
        if extra_params:
            param_list.extend(extra_params)
        promoted_resource_params = (
            self.rust_entry_resource_params_by_function_id.get(id(func), [])
            if shader_type
            else []
        )
        for p in param_list:
            self.register_glsl_buffer_block_metadata(p)
            self.register_variable_type(
                p.name,
                self.function_parameter_type(p),
                scope="local",
            )
        for resource_info in promoted_resource_params:
            self.register_variable_type(
                resource_info["node"].name,
                resource_info["type_name"],
                scope="local",
            )
        self.current_mutated_names = self.collect_mutated_binding_names(
            getattr(func, "body", None)
        )
        saved_workgroup_references = self.bind_rust_workgroup_references(
            [p.name for p in param_list]
            + [info["node"].name for info in promoted_resource_params]
        )

        inferred_constraints = self.combined_function_generic_constraints(func)
        self.current_function_generic_constraints = inferred_constraints

        if hasattr(func, "return_type"):
            return_type = self.convert_type_node_to_string(func.return_type)
        else:
            return_type = "void"
        self.current_return_type = return_type
        return_semantic = self.node_semantic(func)
        fragment_output_info = None
        if self.map_type(return_type) == "()" and return_semantic is None:
            fragment_output_info = self.rust_single_fragment_output(
                shader_type, param_list
            )
        if fragment_output_info is not None:
            output_param, return_type, return_semantic = fragment_output_info
            self.current_return_type = return_type
            param_list = [param for param in param_list if param is not output_param]
        if shader_type == GEOMETRY_STAGE:
            if param_list and not getattr(stage_node, "layout_qualifiers", None):
                # HLSL's form: its primitive and stream contracts are checked before the form is refused.
                self.validate_rust_geometry_stage(func, param_list)
            refuse_rust_geometry_entry(self, func, param_list, return_type)
        if shader_type in TESSELLATION_STAGES:
            refuse_rust_tessellation_entry(self, func, param_list, return_type)
        if shader_type in self.rust_mesh_stage_names() and (
            id(func) not in self.rust_mesh_modes
        ):
            self.validate_rust_mesh_stage(func, param_list, shader_type, stage_node)
        self.validate_rust_return_semantic(shader_type, return_type, return_semantic)
        self.validate_rust_struct_return_semantics(shader_type, return_type)
        self.validate_rust_stage_parameter_semantics(shader_type, param_list)

        stage_interface = None
        if shader_type in GRAPHICS_STAGES:
            stage_interface = self.plan_rust_gpu_stage_interface(
                func, shader_type, param_list, return_type, return_semantic, stage_node
            )
            self.current_rust_stage_outputs = stage_interface.outputs
        elif shader_type == "compute":
            stage_interface = self.plan_rust_gpu_compute_interface(
                func, param_list, return_type
            )
        param_types = [self.function_parameter_type(p) for p in param_list]
        reference_lifetime = self.function_reference_return_lifetime(
            func,
            return_type,
            param_types,
        )

        params = []
        local_alias_declarations = []
        emitted_param_names = set()
        parameter_names = [p.name for p in param_list if getattr(p, "name", None)]
        if stage_interface is not None:
            params.extend(stage_interface.params)
            local_alias_declarations.extend(stage_interface.prologue)
        for p, param_type in zip(
            param_list if stage_interface is None else [], param_types
        ):
            self.register_glsl_buffer_block_metadata(p)
            source_param_name = p.name
            semantic = self.node_semantic(p)
            if shader_type == "compute":
                dispatch_thread_id_bridge = (
                    self.rust_compute_global_invocation_id_parameter_bridge(
                        p, param_type, semantic, emitted_param_names, parameter_names
                    )
                )
                if dispatch_thread_id_bridge is not None:
                    param_name, param_rust_type, local_alias = dispatch_thread_id_bridge
                    self.register_variable_type(param_name, "uint3", scope="local")
                    self.register_variable_type(
                        source_param_name, param_type, scope="local"
                    )
                    params.append(f"{param_name}: {param_rust_type}")
                    local_alias_declarations.append(local_alias)
                    emitted_param_names.add(param_name)
                    continue

            self.register_variable_type(source_param_name, param_type, scope="local")
            register_rust_gpu_ray_query_parameter(self, p)
            param_name = self.rust_identifier(source_param_name)
            if shader_type is None and is_output_parameter(p):
                # GLSL copy-in/copy-out; see rust_output_parameters.
                reference_name = self.rust_output_parameter_reference_name(
                    func, param_name
                )
                mapped_param_type = self.map_function_parameter_type_with_lifetime(
                    param_type, reference_lifetime
                )
                params.append(f"{reference_name}: &mut {mapped_param_type}")
                local_alias_declarations.append(
                    f"let mut {param_name}: {mapped_param_type} = *{reference_name};"
                )
                self.current_rust_output_parameters.append((reference_name, param_name))
                emitted_param_names.add(reference_name)
                continue
            if source_param_name in self.current_mutated_names or (
                self.function_parameter_requires_mut_binding(
                    p,
                    inferred_constraints,
                )
            ):
                param_name = f"mut {param_name}"
            params.append(
                f"{param_name}: "
                f"{self.map_function_parameter_type_with_lifetime(param_type, reference_lifetime)}"
            )
            emitted_param_names.add(param_name)
        local_alias_declarations.extend(
            self.add_rust_entry_resources(
                params, promoted_resource_params, func, stage_node, shader_type
            )
        )

        params_str = ", ".join(params) if params else ""
        self.retype_rust_workgroup_references()

        if shader_type in GRAPHICS_STAGES:
            code += self.rust_gpu_stage_attribute(shader_type, stage_interface)
        elif shader_type == "compute":
            code += self.generate_rust_compute_stage_attribute(func, stage_node)
        elif shader_type == GEOMETRY_STAGE:
            code += rust_geometry_stage_attribute(self)
        elif shader_type in TESSELLATION_STAGES:
            code += rust_tessellation_stage_attribute(self, shader_type)
        elif id(func) in self.rust_mesh_modes:
            code += rust_mesh_stage_attribute(self, func)
        elif id(func) in self.rust_ray_modes:
            code += rust_ray_stage_attribute(self, func)
        elif shader_type in self.rust_ray_stage_names():
            code += (
                "// CrossGL ray stage: "
                f"{self.rust_ray_stage_metadata_name(shader_type)}\n"
            )
        if return_semantic and stage_interface is None:
            code += (
                f"// CrossGL return semantic: {self.map_semantic(return_semantic)}\n"
            )
        if shader_type and stage_interface is None:
            for param in param_list:
                param_semantic = self.node_semantic(param)
                if param_semantic:
                    code += (
                        f"// CrossGL parameter semantic: {param.name}: "
                        f"{self.map_semantic(param_semantic)}\n"
                    )

        generic_params = self.format_function_generic_params(
            func,
            extra_constraints=inferred_constraints,
            lifetime=reference_lifetime,
        )
        emitted_name = self.rust_identifier(function_name or func.name)
        emitted_return_type = (
            "()"
            if stage_interface is not None
            else self.map_type_with_lifetime(return_type, reference_lifetime)
        )
        code += (
            f"pub fn {emitted_name}{generic_params}({params_str}) "
            f"-> {emitted_return_type} {{\n"
        )

        if stage_node is not None:
            for variable in getattr(stage_node, "local_variables", []) or []:
                if self.is_rust_shared_variable(
                    variable
                ) and not self.is_promoted_rust_entry_resource(variable):
                    code += self.generate_statement(variable, indent + 1)
        for declaration in local_alias_declarations:
            code += "    " * (indent + 1) + declaration + "\n"

        body = getattr(func, "body", [])
        body_statements = []
        if fragment_output_info is not None:
            code += self.fragment_output_declaration(
                body, fragment_output_info, indent, reference_lifetime
            )
        if hasattr(body, "statements"):
            body_statements = body.statements
        elif isinstance(body, list):
            body_statements = body
        if self.current_rust_stage_outputs and self.map_type(return_type) != "()":
            # The entry's result goes to output parameters, so a trailing value expression is its return.
            body_statements = tail_expression_as_return(body_statements)
        if shader_type in MESH_STAGES:
            body_statements = task_payload_statements(
                self, func, shader_type, stage_node, body_statements
            )
        for stmt in body_statements:
            code += self.generate_statement(stmt, indent + 1)
        if self.current_rust_output_parameters and not self.statement_body_terminates(
            body_statements
        ):
            code += self.rust_output_parameter_copy_back("    " * (indent + 1))
        if any(
            output[-1] for output in self.current_rust_stage_outputs
        ) and not self.statement_body_terminates(body_statements):
            code += self.generate_rust_stage_output_return("  " * (indent + 1), None)
        if fragment_output_info is not None and not self.statement_body_terminates(
            body_statements
        ):
            output_param = fragment_output_info[0]
            output_name = self.rust_identifier(getattr(output_param, "name", None))
            if stage_interface is not None:
                code += self.generate_rust_stage_output_return(
                    "  " * (indent + 1), output_name
                )
            else:
                code += "  " * (indent + 1) + f"return {output_name};\n"

        code += "  " * indent + "}\n\n"
        self.variable_types = saved_variable_types
        self.local_variable_names = saved_local_variable_names
        self.acceleration_locals = saved_acceleration_locals
        self.glsl_buffer_block_accesses = saved_glsl_buffer_block_accesses
        self.glsl_buffer_block_layouts = saved_glsl_buffer_block_layouts
        self.current_return_type = saved_return_type
        self.current_shader_type = saved_shader_type
        self.current_generic_param_names = saved_generic_param_names
        self.current_function_generic_constraints = saved_function_generic_constraints
        self.current_mutated_names = saved_mutated_names
        self.current_rust_output_parameters = saved_output_parameters
        self.current_rust_stage_outputs = saved_stage_outputs
        self.restore_rust_workgroup_references(saved_workgroup_references)
        return self.rust_host_sized_entry(
            func, stage_node, shader_type, emitted_name, code
        )

    def is_function_prototype(self, func):
        return isinstance(func, FunctionNode) and getattr(func, "body", None) is None

    def builtin_function_result_type(self, func_name, arguments):
        """Infer result types for shader intrinsics emitted as Rust prelude calls."""
        if not isinstance(func_name, str):
            return None

        if not self.is_user_defined_function(func_name):
            atomic_type = rust_memory_atomic_result_type(self, func_name, arguments)
            if atomic_type is not None:
                return atomic_type
            math_type = rust_gpu_math_result_type(self, func_name, arguments)
            if math_type is not None:
                return math_type
            image_type = rust_gpu_image_result_type(self, func_name, arguments)
            if image_type is not None:
                return image_type

        mapped_name = self.mapped_function_name(func_name, len(arguments), arguments)
        arg_types = [self.expression_result_type(arg) for arg in arguments]

        bitcast_alias_component_type = {
            "asfloat": "float",
            "asint": "int",
            "asuint": "uint",
        }.get(func_name)
        if bitcast_alias_component_type is not None and arg_types:
            source_component_type = self.bitcast_argument_component_type(arg_types[0])
            if source_component_type not in {"float", "int", "uint"}:
                return None
            return self.bitcast_value_type(
                arg_types[0],
                bitcast_alias_component_type,
            )

        wave_type = self.wave_helper_result_type(mapped_name, arg_types)
        if wave_type is not None:
            return wave_type

        handled = self.rust_resource_builtin_result_type(
            func_name, arg_types, mapped_name
        )
        if handled is not UNHANDLED:
            return handled

        handled = self.rust_math_builtin_result_type(arg_types, mapped_name)
        if handled is not UNHANDLED:
            return handled

        handled = self.rust_bitwise_numeric_builtin_result_type(arg_types, mapped_name)
        if handled is not UNHANDLED:
            return handled

        return None

    def escape_literal(self, value, quote):
        text = str(value)
        escaped = []
        for index, char in enumerate(text):
            if char == "\n":
                escaped.append("\\n")
            elif char == "\r":
                escaped.append("\\r")
            elif char == "\t":
                escaped.append("\\t")
            elif char == quote and (index == 0 or text[index - 1] != "\\"):
                escaped.append("\\" + char)
            else:
                escaped.append(char)
        return "".join(escaped)

    def map_type(self, vtype):
        """Map a CrossGL type name or type node to a Rust type string."""
        if vtype is None:
            return "f32"

        vtype_str = self.type_name_string(vtype)

        reference_parts = self.reference_type_parts(vtype_str)
        if reference_parts is not None:
            is_mutable, referenced_type = reference_parts
            mutability = "mut " if is_mutable else ""
            return f"&{mutability}{self.map_reference_pointee_type(referenced_type)}"

        pointer_parts = self.pointer_type_parts(vtype_str)
        if pointer_parts is not None:
            is_mutable, pointee_type = pointer_parts
            mutability = "mut" if is_mutable else "const"
            return f"*{mutability} {self.map_reference_pointee_type(pointee_type)}"

        function_pointer = self.map_function_pointer_type(vtype_str)
        if function_pointer is not None:
            return function_pointer

        if self.callable_signature_parts(vtype_str) is not None:
            return vtype_str

        patch_type = self.rust_tessellation_patch_mapped_type(vtype_str)
        if patch_type is not None:
            return patch_type

        matrix_alias = self.normalize_hlsl_matrix_type_name(vtype_str)
        if matrix_alias != vtype_str:
            return self.map_type(matrix_alias)

        base_type, sizes = self.c_array_type_parts(vtype_str)
        # Brackets that do not end the name, as in the callee ``pick<float[2]>``,
        # are not an array suffix; the generic mapping below spells its argument.
        if sizes:
            base_mapped = self.map_type(base_type)
            rust_type = self.qualify_colliding_runtime_type(base_mapped)
            for size in reversed(sizes):
                if size is None:
                    rust_type = f"Vec<{rust_type}>"
                else:
                    rust_type = f"[{rust_type}; {size}]"
            return rust_type

        mapped_type = self.type_mapping.get(vtype_str)
        if mapped_type is not None:
            return self.qualify_colliding_runtime_type(mapped_type)

        image_type = formatless_image_type(vtype_str)
        if image_type is not None:
            # rust_gpu_images spells a storage image's format into its type.
            return self.map_type(image_type)

        generic_type = self.map_generic_type_string(vtype_str)
        if generic_type is not None:
            return generic_type

        return self.rust_type_identifier(vtype_str)

    def rust_type_identifier(self, name):
        """A user type name; a Rust keyword (``type``, ``match``) is written as a raw identifier ``r#type``."""
        name = str(name)
        if name in self.rust_reserved_identifiers() and name not in {
            "self",
            "Self",
            "super",
            "crate",
        }:
            return f"r#{name}"
        return name

    def map_type_with_lifetime(self, vtype, lifetime):
        if lifetime is None:
            return self.map_type(vtype)

        vtype_str = self.type_name_string(vtype)
        reference_parts = self.reference_type_parts(vtype_str)
        if reference_parts is None:
            return self.map_type(vtype)

        is_mutable, referenced_type = reference_parts
        mutability = "mut " if is_mutable else ""
        return (
            f"&{lifetime} {mutability}"
            f"{self.map_reference_pointee_type(referenced_type)}"
        )

    def reference_type_parts(self, type_name):
        type_name = str(type_name).strip()
        if type_name.startswith("&mut "):
            return True, type_name[len("&mut ") :].strip()
        if type_name.startswith("&") and not type_name.startswith("&'"):
            return False, type_name[1:].strip()
        return None

    def reference_type_parts_for_type(self, type_name):
        type_name = self.type_name_string(type_name)
        if type_name is None:
            return None
        return self.reference_type_parts(type_name)

    def pointer_type_parts(self, type_name):
        type_name = str(type_name).strip()
        if type_name.startswith("*mut "):
            return True, type_name[len("*mut ") :].strip()
        if type_name.startswith("*const "):
            return False, type_name[len("*const ") :].strip()
        return None

    def map_reference_pointee_type(self, type_name):
        type_name = str(type_name).strip()
        if type_name in {"str", "string"}:
            return "str"
        if type_name.endswith("[]") and type_name.count("[") == 1:
            # A reference to an unsized array is a slice: a storage buffer's runtime array, whose 3-vectors take
            # 4-vector slots (rust_gpu_storage).
            element = type_name[:-2].strip()
            padded = PADDED_ELEMENTS.get(element)
            if padded is not None:
                return f"[{padded}]"
            if self.normalize_scalar_type(element) == "bool" or element.startswith(
                "bvec"
            ):
                raise RustRefusal(
                    "resource: a storage buffer of bool has no SPIR-V layout; rust-gpu cannot bind one"
                )
            return f"[{self.map_type(element)}]"
        return self.map_type(type_name)

    def map_function_pointer_type(self, type_name):
        type_name = str(type_name).strip()
        if not type_name.startswith("fn"):
            return None

        open_index = type_name.find("(")
        if type_name[:open_index].strip() != "fn":
            return None
        close_index = self.find_matching_delimiter(type_name, open_index, "(", ")")
        if close_index is None:
            return None

        params_text = type_name[open_index + 1 : close_index].strip()
        suffix = type_name[close_index + 1 :].strip()
        if not suffix.startswith("->"):
            return None

        return_type = suffix[2:].strip()
        params = []
        if params_text:
            params = [
                self.map_type(param_type.strip())
                for param_type in self.split_top_level_list(params_text)
                if param_type.strip()
            ]
        return f"fn({', '.join(params)}) -> {self.map_type(return_type)}"

    def qualify_colliding_runtime_type(self, rust_type):
        """Disambiguate built-in math types when user declarations reuse their names."""
        rust_type = str(rust_type)
        if rust_type.startswith("math::"):
            return rust_type
        base_type = rust_type.split("<", 1)[0]
        if base_type in self.runtime_type_collisions:
            return f"math::{rust_type}"
        return rust_type

    def map_generic_type_string(self, type_name):
        """Map primitive arguments inside a generic type string."""
        if "<" not in type_name or not type_name.endswith(">"):
            return None

        base_type, args_text = type_name.split("<", 1)
        args_text = args_text[:-1]
        args = self.split_top_level_generic_args(args_text)
        mapped_args = [self.map_type(arg.strip()) for arg in args if arg.strip()]
        if not mapped_args:
            return None

        mapped_base = self.type_mapping.get(base_type)
        if mapped_base is None:
            reason = rust_generic_template_reason(base_type)
            if reason is not None:
                return self.refuse_lowering(reason, type_name)
            # A user or Rust template (Option, Result, a declared generic structure) is spelled the same.
            mapped_base = base_type
        if "<" in mapped_base:
            mapped_base = mapped_base.split("<", 1)[0]
        return f"{mapped_base}<{', '.join(mapped_args)}>"

    def split_top_level_generic_args(self, args_text):
        """Split generic arguments without breaking nested generic arguments."""
        args = []
        current = []
        depth = 0

        for char in args_text:
            if char == "<":
                depth += 1
            elif char == ">" and depth > 0:
                depth -= 1
            elif char == "," and depth == 0:
                args.append("".join(current))
                current = []
                continue

            current.append(char)

        if current:
            args.append("".join(current))

        return args

    def rust_constructor_path(self, rust_type):
        """Return a Rust path suitable for associated constructor calls."""
        rust_type = str(rust_type)
        if "<" not in rust_type:
            return rust_type
        return rust_type.replace("<", "::<", 1)

    def map_operator(self, op):
        """``op`` spelled for Rust; an operator CrossGL does not define is refused."""
        return rust_operator(op)

    def map_semantic(self, semantic):
        """Map a CrossGL semantic to the Rust backend attribute name."""
        if not semantic:
            return ""
        mapped = self.semantic_map.get(semantic)
        if mapped is not None:
            return mapped
        reason = rust_unmapped_semantic_reason(semantic)
        if reason is not None:
            return self.refuse_lowering(reason, str(semantic))
        return semantic
