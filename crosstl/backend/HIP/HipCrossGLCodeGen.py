"""HIP to CrossGL Code Generator"""

import re

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from ...translator.entry_names import stage_entry_attribute
from ...translator.semantics.warp import ORDERED_WORKGROUP_BARRIER
from ..common_ast import InitializerListNode
from ..compound_literals import CompoundLiteralMixin
from ..CUDA.anonymous_members import reach_anonymous_members
from ..CUDA.array_extents import IntegerConstants
from ..CUDA.array_parameters import adjust_array_parameters
from ..CUDA.array_pointers import pointed_array
from ..CUDA.bit_fields import lower_bit_fields
from ..CUDA.block_votes import BlockVoteLibrary, insert_block_vote_functions
from ..CUDA.buffer_layout_import import EmittedBufferLayouts
from ..CUDA.buffer_memory_qualifiers import buffer_memory_attributes
from ..CUDA.callee_resource_hints import CalleeResourceHintMixin
from ..CUDA.deduced_types import DeducedTypes
from ..CUDA.device_traps import check_kernel_traps
from ..CUDA.directed_rounding import (
    DirectedRoundingLibrary,
    insert_directed_rounding_functions,
)
from ..CUDA.distinct_locals import separate_local_types
from ..CUDA.function_templates import (
    collect_function_templates,
    generic_prefix,
    template_parameters,
)
from ..CUDA.generated_matrix_functions import drop_generated_matrix_functions
from ..CUDA.group_parameters import GroupParameters, tile_in_block, tile_meta_group
from ..CUDA.host_functions import HOST_FUNCTION_ATTRIBUTE, host_functions
from ..CUDA.keyword_renames import source_identifier_names
from ..CUDA.lambda_functions import lower_lambdas
from ..CUDA.library_functions import define_library_functions
from ..CUDA.local_aliases import name_local_aliases
from ..CUDA.local_memory_spaces import drop_block_scope_externs
from ..CUDA.local_records import refuse_local_records
from ..CUDA.member_enumerations import lower_member_enumerations, settle_enumerations
from ..CUDA.memory_calls import lower_memory_calls
from ..CUDA.minifloats import lower_minifloats
from ..CUDA.numeric_limits import resolve_numeric_limits
from ..CUDA.parameter_defaults import merge_declared_defaults, parameter_default_suffix
from ..CUDA.pointer_casts import crossgl_cast, referenced_type
from ..CUDA.pointer_math_import import sine_cosine_statements
from ..CUDA.product_profile import ProfiledProducts, checked_profile
from ..CUDA.record_sizes import fold_record_sizes
from ..CUDA.record_views import read_record_views
from ..CUDA.reference_parameters import ReferenceParameters
from ..CUDA.single_precision_calls import narrow_single_precision_arguments
from ..CUDA.standard_functions import name_standard_functions
from ..CUDA.static_functions import hoist_static_functions_of_statements
from ..CUDA.static_local_memory import hoist_static_locals_of_statements
from ..CUDA.static_members import hoist_static_members_of_statements
from ..CUDA.std_arrays import lower_std_arrays
from ..CUDA.structured_bindings import lower_structured_bindings
from ..CUDA.surface_formats import SurfaceElementKey, declared_variable_types
from ..CUDA.template_instances import TypeReader, instantiate_templates
from ..CUDA.unknown_types import refuse_unknown_types
from ..CUDA.unreferenced_functions import (
    drop_unreferenced_functions,
    drop_unused_static_variants,
)
from ..import_refusals import HipImportRefused, ImportRefusalMixin
from ..no_contraction import (
    PRECISE_FUNCTION_ATTRIBUTE,
    function_requires_no_contraction,
)
from ..switch_scope_declarations import share_switch_declarations
from ..thread_hierarchy import (
    kernel_workgroup_size_attribute,
    normalize_threadgroup_size_option,
)
from ..union_initializers import construct_unions_of_statements
from .crossgl_codegen.declarations import HipDeclarationMixin
from .crossgl_codegen.expressions import HipExpressionMixin
from .crossgl_codegen.intrinsics import HipIntrinsicMixin
from .crossgl_codegen.literals import HipLiteralMixin
from .crossgl_codegen.math_intrinsics import HipMathIntrinsicMixin
from .crossgl_codegen.name_scopes import HipNameScopeMixin
from .crossgl_codegen.record_calls import HipRecordCallMixin
from .crossgl_codegen.record_materialization import HipRecordMaterializationMixin
from .crossgl_codegen.record_semantics import HipRecordSemanticMixin
from .crossgl_codegen.records import HipRecordMixin
from .crossgl_codegen.resource_hints import HipResourceHintMixin
from .crossgl_codegen.runtime_calls import HipRuntimeCallMixin
from .crossgl_codegen.runtime_execution_calls import HipRuntimeExecutionCallMixin
from .crossgl_codegen.runtime_graph_calls import HipRuntimeGraphCallMixin
from .crossgl_codegen.runtime_memory_calls import HipRuntimeMemoryCallMixin
from .crossgl_codegen.runtime_module_calls import HipRuntimeModuleCallMixin
from .crossgl_codegen.statements import HipStatementMixin
from .crossgl_codegen.struct_methods import lower_hip_struct_methods
from .crossgl_codegen.surfaces import HipSurfaceMixin
from .crossgl_codegen.textures import HipTextureMixin
from .crossgl_codegen.type_conversion import HipTypeConversionMixin
from .crossgl_codegen.union_layouts import HipUnionLayoutMixin
from .crossgl_codegen.wave_shuffles import (
    ballot_mask,
    is_repeatable,
    is_runtime_width,
    runtime_width_shuffle,
)
from .HipAst import (
    ArrayAccessNode,
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    StructNode,
    TypeAliasNode,
    UnaryOpNode,
    VariableNode,
)


class HipRecordSemanticError(ValueError):
    """Raised when used C++ record semantics cannot survive CrossGL lowering."""

    project_diagnostic_code = "project.translate.hip-record-semantics-unsupported"
    missing_capabilities = ("hip.record-lifecycle-layout-lowering",)

    def __init__(self, feature, record_name, context):
        self.feature = feature
        self.record_name = record_name
        self.context = context
        super().__init__(
            f"HIP {feature} is unsupported for record '{record_name}' in {context}"
        )


class HipSurfaceByteOffsetError(TranslationDiagnostic):
    """A HIP surface call whose x byte offset cannot be shown to be a multiple of the element size.

    HIP surface functions take x as a byte offset while CrossGL ``imageLoad``/``imageStore``
    take a texel coordinate, so the frontend must divide the offset by the element size. When
    the offset cannot be proven to be a multiple of that size, passing it through unchanged
    would silently address the wrong texel, so the call is refused instead.
    """

    code = CODE_PREFIX + "hip-surface-byte-offset-unproven"


class HipToCrossGLConverter(
    HipRecordMaterializationMixin,
    HipLiteralMixin,
    HipResourceHintMixin,
    HipNameScopeMixin,
    HipRuntimeCallMixin,
    HipRuntimeMemoryCallMixin,
    HipRuntimeExecutionCallMixin,
    HipRuntimeGraphCallMixin,
    HipRuntimeModuleCallMixin,
    HipRecordMixin,
    HipDeclarationMixin,
    HipRecordSemanticMixin,
    HipRecordCallMixin,
    HipIntrinsicMixin,
    HipMathIntrinsicMixin,
    HipTextureMixin,
    CalleeResourceHintMixin,
    HipSurfaceMixin,
    HipExpressionMixin,
    HipStatementMixin,
    HipTypeConversionMixin,
    CompoundLiteralMixin,
    HipUnionLayoutMixin,
    ImportRefusalMixin,
):
    """Serialize HIP backend AST nodes back into CrossGL source.

    A HIP construct with no faithful CrossGL form is refused with :class:`HipImportRefused`; no CrossGL program is
    returned while a refusal is pending.
    """

    IMPORT_REFUSAL_TYPE = HipImportRefused

    SOURCE_LANGUAGE_NAME = "HIP"
    # The qualifiers of a program variable that nothing can set, not even the host.
    CONSTANT_QUALIFIERS = ("const", "constexpr")
    # Whether a file-scope FP_CONTRACT OFF pragma is in effect (crosstl/backend/no_contraction.py).
    fp_contract_file_scope_off = False
    ERASE_CONCRETE_TYPE_ALIASES = True
    RECORD_SEMANTIC_ERROR = HipRecordSemanticError

    CPP_NUMERIC_LITERAL_WITH_SEPARATOR = re.compile(
        r"^(?=.*')"
        r"(?:"
        r"0[xX](?:(?:[0-9a-fA-F](?:'?[0-9a-fA-F])*)?\.(?:[0-9a-fA-F](?:'?[0-9a-fA-F])*)|(?:[0-9a-fA-F](?:'?[0-9a-fA-F])*)\.?)[pP][+-]?\d(?:'?\d)*"
        r"|"
        r"0[xX][0-9a-fA-F](?:'?[0-9a-fA-F])*"
        r"|0[bB][01](?:'?[01])*"
        r"|(?:\d(?:'?\d)*)(?:\.(?:\d(?:'?\d)*)?)?"
        r"(?:[eE][+-]?\d(?:'?\d)*)?"
        r"|(?:\d(?:'?\d)*)?\.(?:\d(?:'?\d)*)(?:[eE][+-]?\d(?:'?\d)*)?"
        r")"
        r"[fFdDlLuU]*$"
    )
    CPP_INTEGER_LITERAL = re.compile(
        r"^(?P<body>"
        r"0[xX][0-9a-fA-F](?:'?[0-9a-fA-F])*"
        r"|0[bB][01](?:'?[01])*"
        r"|\d(?:'?\d)*"
        r")(?P<suffix>[uUlL]*)$"
    )

    HIP_RUNTIME_ERROR_WRAPPER_NAMES = {
        "CHECK_HIP",
        "HIP_CHECK",
        "HIPCHECK",
        "checkHip",
        "checkHipErrors",
        "hipCheck",
    }

    VECTOR_TYPE_MAPPING = {
        "half2": "vec2<f16>",
        "float2": "vec2<f32>",
        "float3": "vec3<f32>",
        "float4": "vec4<f32>",
        "double2": "vec2<f64>",
        "double3": "vec3<f64>",
        "double4": "vec4<f64>",
        "int2": "vec2<i32>",
        "int3": "vec3<i32>",
        "int4": "vec4<i32>",
        "uint2": "vec2<u32>",
        "uint3": "vec3<u32>",
        "uint4": "vec4<u32>",
        "char2": "vec2<i8>",
        "char3": "vec3<i8>",
        "char4": "vec4<i8>",
        "uchar2": "vec2<u8>",
        "uchar3": "vec3<u8>",
        "uchar4": "vec4<u8>",
        "short2": "vec2<i16>",
        "short3": "vec3<i16>",
        "short4": "vec4<i16>",
        "ushort2": "vec2<u16>",
        "ushort3": "vec3<u16>",
        "ushort4": "vec4<u16>",
        "long2": "vec2<i64>",
        "long3": "vec3<i64>",
        "long4": "vec4<i64>",
        "ulong2": "vec2<u64>",
        "ulong3": "vec3<u64>",
        "ulong4": "vec4<u64>",
        "longlong2": "vec2<i64>",
        "longlong3": "vec3<i64>",
        "longlong4": "vec4<i64>",
        "ulonglong2": "vec2<u64>",
        "ulonglong3": "vec3<u64>",
        "ulonglong4": "vec4<u64>",
    }
    VECTOR1_TYPE_MAPPING = {
        "char1": "i8",
        "uchar1": "u8",
        "short1": "i16",
        "ushort1": "u16",
        "int1": "i32",
        "uint1": "u32",
        "long1": "i64",
        "ulong1": "u64",
        "longlong1": "i64",
        "ulonglong1": "u64",
        "float1": "f32",
        "double1": "f64",
    }
    CROSSL_SCALAR_TYPES = {
        "bool",
        "f16",
        "f32",
        "f64",
        "i8",
        "i16",
        "i32",
        "i64",
        "u8",
        "u16",
        "u32",
        "u64",
    }
    VECTOR_CONSTRUCTOR_MAPPING = {
        **VECTOR1_TYPE_MAPPING,
        **VECTOR_TYPE_MAPPING,
        **{
            f"make_{name}": mapped
            for name, mapped in {
                **VECTOR1_TYPE_MAPPING,
                **VECTOR_TYPE_MAPPING,
            }.items()
        },
    }
    HIP_TEXTURE_TYPE_MAPPING = {
        "1": "sampler1D",
        "2": "sampler2D",
        "3": "sampler3D",
        "hipTextureType1D": "sampler1D",
        "hipTextureType1DLayered": "sampler1DArray",
        "hipTextureType2D": "sampler2D",
        "hipTextureType2DLayered": "sampler2DArray",
        "hipTextureType3D": "sampler3D",
        "hipTextureTypeCubemap": "samplerCube",
        "hipTextureTypeCubemapLayered": "samplerCubeArray",
        "cudaTextureType1D": "sampler1D",
        "cudaTextureType1DLayered": "sampler1DArray",
        "cudaTextureType2D": "sampler2D",
        "cudaTextureType2DLayered": "sampler2DArray",
        "cudaTextureType3D": "sampler3D",
        "cudaTextureTypeCubemap": "samplerCube",
        "cudaTextureTypeCubemapLayered": "samplerCubeArray",
    }
    HIP_SURFACE_TYPE_MAPPING = {
        "1": "image1D",
        "2": "image2D",
        "3": "image3D",
        "hipSurfaceType1D": "image1D",
        "hipSurfaceType1DLayered": "image1DArray",
        "hipSurfaceType2D": "image2D",
        "hipSurfaceType2DLayered": "image2DArray",
        "hipSurfaceType3D": "image3D",
        "hipSurfaceTypeCubemap": "imageCube",
        "hipSurfaceTypeCubemapLayered": "imageCubeArray",
        "cudaSurfaceType1D": "image1D",
        "cudaSurfaceType1DLayered": "image1DArray",
        "cudaSurfaceType2D": "image2D",
        "cudaSurfaceType2DLayered": "image2DArray",
        "cudaSurfaceType3D": "image3D",
        "cudaSurfaceTypeCubemap": "imageCube",
        "cudaSurfaceTypeCubemapLayered": "imageCubeArray",
    }
    HIP_TEXTURE_CALL_TYPE_HINTS = {
        "tex1D": "sampler1D",
        "tex1Dfetch": "sampler1D",
        "tex1DLod": "sampler1D",
        "tex1DGrad": "sampler1D",
        "tex2D": "sampler2D",
        "tex2DLod": "sampler2D",
        "tex2DGrad": "sampler2D",
        "tex2Dgather": "sampler2D",
        "tex3D": "sampler3D",
        "tex3DLod": "sampler3D",
        "tex3DGrad": "sampler3D",
        "texCubemap": "samplerCube",
        "texCubemapLod": "samplerCube",
        "texCubemapGrad": "samplerCube",
        "tex1DLayered": "sampler1DArray",
        "tex1DLayeredLod": "sampler1DArray",
        "tex1DLayeredGrad": "sampler1DArray",
        "tex2DLayered": "sampler2DArray",
        "tex2DLayeredLod": "sampler2DArray",
        "tex2DLayeredGrad": "sampler2DArray",
        "texCubemapLayered": "samplerCubeArray",
        "texCubemapLayeredLod": "samplerCubeArray",
        "texCubemapLayeredGrad": "samplerCubeArray",
    }
    HIP_SURFACE_CALL_TYPE_HINTS = {
        "surf1Dread": "image1D",
        "surf1Dwrite": "image1D",
        "surf1DLayeredread": "image1DArray",
        "surf1DLayeredwrite": "image1DArray",
        "surf2Dread": "image2D",
        "surf2Dwrite": "image2D",
        "surf3Dread": "image3D",
        "surf3Dwrite": "image3D",
        "surf2DLayeredread": "image2DArray",
        "surf2DLayeredwrite": "image2DArray",
        "surfCubemapread": "imageCube",
        "surfCubemapwrite": "imageCube",
        "surfCubemapLayeredread": "imageCubeArray",
        "surfCubemapLayeredwrite": "imageCubeArray",
    }
    HIP_FUNCTION_ATTRIBUTE_MEMBERS = {
        "binaryVersion",
        "cacheModeCA",
        "constSizeBytes",
        "localSizeBytes",
        "maxDynamicSharedSizeBytes",
        "maxThreadsPerBlock",
        "numRegs",
        "preferredShmemCarveout",
        "ptxVersion",
        "sharedSizeBytes",
    }
    HIP_CHANNEL_DESCRIPTOR_MEMBERS = {"f", "w", "x", "y", "z"}
    HIP_ARRAY_DESCRIPTOR_MEMBERS = {"Format", "Height", "NumChannels", "Width"}
    HIP_ARRAY3D_DESCRIPTOR_MEMBERS = {
        "Depth",
        "Flags",
        "Format",
        "Height",
        "NumChannels",
        "Width",
    }
    HIP_EXTENT_MEMBERS = {"depth", "height", "width"}
    HIP_RESOURCE_DESCRIPTOR_MEMBERS = {"resType"}
    HIP_RESOURCE_DESCRIPTOR_NESTED_MEMBERS = {
        "res.linear.desc.f",
        "res.linear.desc.w",
        "res.linear.desc.x",
        "res.linear.desc.y",
        "res.linear.desc.z",
        "res.linear.sizeInBytes",
        "res.pitch2D.desc.f",
        "res.pitch2D.desc.w",
        "res.pitch2D.desc.x",
        "res.pitch2D.desc.y",
        "res.pitch2D.desc.z",
        "res.pitch2D.height",
        "res.pitch2D.pitchInBytes",
        "res.pitch2D.width",
    }
    HIP_TEXTURE_DESCRIPTOR_MEMBERS = {
        "disableTrilinearOptimization",
        "filterMode",
        "flags",
        "maxAnisotropy",
        "maxMipmapLevelClamp",
        "minMipmapLevelClamp",
        "mipmapFilterMode",
        "mipmapLevelBias",
        "normalizedCoords",
        "readMode",
        "sRGB",
    }
    HIP_TEXTURE_DESCRIPTOR_INDEXED_MEMBERS = {
        "addressMode[0]",
        "addressMode[1]",
        "addressMode[2]",
        "borderColor[0]",
        "borderColor[1]",
        "borderColor[2]",
        "borderColor[3]",
    }
    HIP_RESOURCE_VIEW_DESCRIPTOR_MEMBERS = {
        "depth",
        "firstLayer",
        "firstMipmapLevel",
        "format",
        "height",
        "lastLayer",
        "lastMipmapLevel",
        "width",
    }
    # ``let``, ``match`` and ``var`` are CrossGL lexer keywords.
    CROSSGL_RESERVED_IDENTIFIERS = {"buffer", "in", "let", "match", "precision", "var"}
    CPP_OPERATOR_FUNCTION_NAME_PARTS = {
        "+": "plus",
        "-": "minus",
        "*": "mul",
        "/": "div",
        "%": "mod",
        "&": "bit_and",
        "|": "bit_or",
        "^": "bit_xor",
        "~": "bit_not",
        "!": "not",
        "=": "assign",
        "<": "lt",
        ">": "gt",
        "+=": "plus_assign",
        "-=": "minus_assign",
        "*=": "mul_assign",
        "/=": "div_assign",
        "%=": "mod_assign",
        "&=": "bit_and_assign",
        "|=": "bit_or_assign",
        "^=": "bit_xor_assign",
        "==": "eq",
        "!=": "ne",
        "<=>": "three_way",
        "<=": "le",
        ">=": "ge",
        "&&": "logical_and",
        "||": "logical_or",
        "<<": "shift_left",
        ">>": "shift_right",
        "<<=": "shift_left_assign",
        ">>=": "shift_right_assign",
        "++": "increment",
        "--": "decrement",
        "[]": "index",
        "()": "call",
    }
    CPP_SCALAR_TYPE_ALIASES = {
        **{
            f"std::{name}": name
            for name in (
                "int8_t",
                "uint8_t",
                "int16_t",
                "uint16_t",
                "int32_t",
                "uint32_t",
                "int64_t",
                "uint64_t",
                "size_t",
            )
        },
        **{
            f"cuda::std::{name}": name
            for name in (
                "int8_t",
                "uint8_t",
                "int16_t",
                "uint16_t",
                "int32_t",
                "uint32_t",
                "int64_t",
                "uint64_t",
                "size_t",
            )
        },
        **{
            f"hip::std::{name}": name
            for name in (
                "int8_t",
                "uint8_t",
                "int16_t",
                "uint16_t",
                "int32_t",
                "uint32_t",
                "int64_t",
                "uint64_t",
                "size_t",
            )
        },
    }
    HIP_FIXED_SCALAR_REPRESENTATION_BYTES = {
        "bool": 1,
        "char": 1,
        "signed char": 1,
        "unsigned char": 1,
        "__int8": 1,
        "signed __int8": 1,
        "unsigned __int8": 1,
        "int8": 1,
        "uint8": 1,
        "int8_t": 1,
        "uint8_t": 1,
        "i8": 1,
        "u8": 1,
        "short": 2,
        "short int": 2,
        "signed short": 2,
        "signed short int": 2,
        "unsigned short": 2,
        "unsigned short int": 2,
        "__int16": 2,
        "signed __int16": 2,
        "unsigned __int16": 2,
        "int16": 2,
        "uint16": 2,
        "int16_t": 2,
        "uint16_t": 2,
        "i16": 2,
        "u16": 2,
        "half": 2,
        "__half": 2,
        "float16_t": 2,
        "f16": 2,
        "int": 4,
        "signed": 4,
        "signed int": 4,
        "unsigned": 4,
        "unsigned int": 4,
        "int32": 4,
        "uint32": 4,
        "int32_t": 4,
        "uint32_t": 4,
        "i32": 4,
        "u32": 4,
        "float": 4,
        "float32_t": 4,
        "f32": 4,
        "long long": 8,
        "long long int": 8,
        "signed long long": 8,
        "signed long long int": 8,
        "unsigned long long": 8,
        "unsigned long long int": 8,
        "__int64": 8,
        "signed __int64": 8,
        "unsigned __int64": 8,
        "int64": 8,
        "uint64": 8,
        "int64_t": 8,
        "uint64_t": 8,
        # HIP runs only on 64-bit hosts (LP64 and LLP64 alike), where both are 64-bit.
        "size_t": 8,
        "ptrdiff_t": 8,
        "intptr_t": 8,
        "uintptr_t": 8,
        "double": 8,
        "float64_t": 8,
        "f64": 8,
    }
    HIP_FIXED_SCALAR_EXPRESSION_TYPES = frozenset(
        {
            "bool",
            "i8",
            "u8",
            "i16",
            "u16",
            "i32",
            "f16",
            "f32",
            "f64",
        }
    )

    def __init__(self, threadgroup_size=None, binary32_multiplication_profile=None):
        self.binary32_multiplication_profile = checked_profile(
            binary32_multiplication_profile
        )
        self.products = None
        # The host picks a HIP kernel's block size at launch time; this option names it.
        self.threadgroup_size = normalize_threadgroup_size_option(threadgroup_size)
        self.indent_level = 0
        self.output = []
        self.block_votes = BlockVoteLibrary(())
        # Inside a __global__ kernel or a __device__ function, where host runtime calls are refused.
        self.in_device_code = False
        self.host_functions = {}
        self.identifier_name_scopes = [{}]
        self.packed_argument_scopes = []
        self.unique_ptr_scopes = [set()]
        self.type_alias_scopes = [{}]
        self.concrete_type_alias_scopes = [{}]
        self.vector1_name_scopes = [{}]
        self.user_function_names = set()
        self.global_resource_object_type_hints = {}
        self.global_surface_variable_types = {}
        self.resource_object_hint_scopes = []
        self.cooperative_group_scopes = [{}]
        self.group_parameters = None
        self.variable_type_scopes = [{}]
        self.integer_constants = IntegerConstants()
        self.device_property_source_scopes = [{}]
        self.device_attribute_source_scopes = [{}]
        self.device_query_source_scopes = [{}]
        self.member_query_source_scopes = [{}]
        self.suppress_device_property_member_access = 0
        self.suppress_device_attribute_value_access = 0
        self.suppress_device_query_value_access = 0
        self.suppress_identifier_name_rewrite = 0
        self.generated_matrix_helper_types = set()
        self.namespace_aliases = {}
        self.source_identifier_names = frozenset()
        self.directed_rounding = None
        self.anonymous_enum_count = 0
        self.global_resource_bindings = {}
        self.global_resource_binding_count = 0
        self.function_local_record_definitions = {}
        self.function_local_record_node_ids = set()
        self.function_local_record_declaration_types = {}
        self.record_name_stack = []
        self.record_definitions = {}
        self.record_qualified_names = {}
        self.enum_value_aliases = {}
        self.enum_underlying_types = {}
        self.unsupported_record_static_constants = set()
        self.function_definitions = {}
        self.return_type_by_node_id = {}
        self.union_active_member_scopes = [{}]
        self.union_object_identity_scopes = [{}]
        self.union_indirect_object_scopes = [set()]
        self.namespace_scope_variable = False
        self.namespace_constant_names = set()
        self.function_templates = {}
        self.function_body_depth = 0

    def generate(self, ast_node):
        """Render ``ast_node`` as CrossGL, or raise :class:`HipImportRefused` listing every construct it cannot carry."""
        return self.refusals.run(self.render_program, ast_node)

    @staticmethod
    def parsed_functions(source):
        """The functions of a CUDA or HIP source text."""
        from .HipLexer import HipLexer
        from .HipParser import HipParser

        return HipParser(HipLexer(source).tokenize()).parse().statements

    def render_program(self, ast_node):
        self.output = []
        self.indent_level = 0
        self.generated_matrix_helper_types = self.collect_generated_matrix_helper_types(
            ast_node
        )
        drop_generated_matrix_functions(self, ast_node.statements)
        lower_member_enumerations(ast_node)
        settle_enumerations(ast_node)
        name_standard_functions(ast_node)
        name_local_aliases(ast_node)
        separate_local_types(ast_node)
        # A lambda expression takes the types of what it captures along.
        DeducedTypes(TypeReader(ast_node), self.parsed_functions).run(ast_node)
        lower_lambdas(ast_node, TypeReader(ast_node))
        lower_std_arrays(ast_node, TypeReader(ast_node))
        instantiate_templates(ast_node, self.parsed_functions)
        check_kernel_traps(ast_node, getattr(self, "whole_program_target", None))
        lower_std_arrays(ast_node, TypeReader(ast_node))
        DeducedTypes(TypeReader(ast_node), self.parsed_functions).run(ast_node)
        narrow_single_precision_arguments(ast_node, TypeReader(ast_node))
        lower_memory_calls(ast_node, TypeReader(ast_node), self.SOURCE_LANGUAGE_NAME)
        fold_record_sizes(ast_node, TypeReader(ast_node), self.SOURCE_LANGUAGE_NAME)
        lower_structured_bindings(
            ast_node, TypeReader(ast_node), self.refuse_import, "HIP"
        )
        drop_unreferenced_functions(ast_node)
        resolve_numeric_limits(ast_node, self.parsed_functions)
        lower_minifloats(ast_node, TypeReader(ast_node).type_of, self.parsed_functions)
        define_library_functions(
            ast_node, TypeReader(ast_node).type_of, self.parsed_functions
        )
        self.host_functions = host_functions(ast_node)
        share_switch_declarations(ast_node)
        settle_enumerations(ast_node, self.refuse_import)
        hoist_static_members_of_statements(ast_node)
        hoist_static_functions_of_statements(ast_node)
        refuse_local_records(
            [item for item in ast_node.statements if getattr(item, "body", None)],
            self.refuse_import,
        )
        lower_hip_struct_methods(
            ast_node,
            self.refuse_import,
            self.collect_generated_matrix_helper_types(ast_node),
        )
        drop_unused_static_variants(ast_node)
        if refuse_unknown_types(ast_node, TypeReader(ast_node), self.refuse_import):
            self.host_functions = host_functions(ast_node)
        reach_anonymous_members(
            ast_node, TypeReader(ast_node), self.refuse_import, "HIP"
        )
        lower_bit_fields(ast_node, TypeReader(ast_node), self.refuse_import, "HIP")
        hoist_static_locals_of_statements(ast_node, self.refuse_import)
        construct_unions_of_statements(
            ast_node,
            lambda: source_identifier_names(ast_node),
            self.CONSTANT_QUALIFIERS,
        )
        drop_block_scope_externs(ast_node, "HIP", self.refuse_import)
        self.source_identifier_names = source_identifier_names(ast_node)
        self.identifier_name_scopes = [{}]
        self.packed_argument_scopes = []
        self.unique_ptr_scopes = [set()]
        self.type_alias_scopes = [{}]
        self.concrete_type_alias_scopes = [{}]
        self.vector1_name_scopes = [{}]
        self.generated_matrix_helper_types = self.collect_generated_matrix_helper_types(
            ast_node
        )
        self.user_function_names = self.collect_user_function_names(ast_node)
        functions = [
            stmt
            for stmt in getattr(ast_node, "statements", None) or []
            if isinstance(stmt, FunctionNode)
        ]
        # A prototype's default arguments belong to its definition (C++17 [dcl.fct.default]).
        merge_declared_defaults(functions)
        # The HIP program keeps its globals among its statements.
        self.global_surface_variable_types = {
            var.name: var.vtype
            for var in getattr(ast_node, "statements", []) or []
            if isinstance(var, VariableNode) and var.name
        }
        self.collect_program_resource_hints(
            ast_node,
            functions,
            self.HIP_TEXTURE_CALL_TYPE_HINTS,
            self.HIP_SURFACE_CALL_TYPE_HINTS,
        )
        self.resource_object_hint_scopes = []
        self.cooperative_group_scopes = [{}]
        self.group_parameters = GroupParameters(
            ast_node, self.cooperative_group_metadata_from_type
        )
        self.variable_type_scopes = [{}]
        self.integer_constants = IntegerConstants(functions)
        self.device_property_source_scopes = [{}]
        self.device_attribute_source_scopes = [{}]
        self.device_query_source_scopes = [{}]
        self.member_query_source_scopes = [{}]
        self.union_active_member_scopes = [{}]
        self.union_object_identity_scopes = [{}]
        self.union_indirect_object_scopes = [set()]
        self.suppress_device_property_member_access = 0
        self.suppress_device_attribute_value_access = 0
        self.suppress_device_query_value_access = 0
        self.suppress_identifier_name_rewrite = 0
        self.namespace_aliases = getattr(ast_node, "namespace_aliases", {}) or {}
        self.anonymous_enum_count = 0
        self.global_resource_binding_count = 0
        self.namespace_constant_names = set()
        self.function_templates = collect_function_templates(ast_node)
        self.function_body_depth = 0
        self.reset_function_local_record_materializations()
        self.prepare_function_local_record_materializations(ast_node)
        self.prepare_record_definitions(ast_node)
        self.refuse_incomplete_record_values(ast_node)
        self.prepare_global_resource_bindings(ast_node)
        adjust_array_parameters(ast_node)
        read_record_views(ast_node)
        self.reference_parameters = ReferenceParameters(ast_node)
        self.emitted_buffer_layouts = self.new_buffer_layouts()
        self.begin_union_layout_contracts()
        self.block_votes = BlockVoteLibrary(self.source_identifier_names)
        self.directed_rounding = DirectedRoundingLibrary(self.source_identifier_names)
        self.products = (
            ProfiledProducts(
                ast_node,
                self.source_identifier_names,
                self.binary32_multiplication_profile,
            )
            if self.binary32_multiplication_profile is not None
            else None
        )
        self.visit(ast_node)
        self.apply_union_layout_contracts()
        self.emitted_buffer_layouts.apply(self.output)
        insert_block_vote_functions(
            self.output, self.block_votes, "// HIP to CrossGL conversion"
        )
        insert_directed_rounding_functions(
            self.output, self.directed_rounding, "// HIP to CrossGL conversion"
        )
        if self.products is not None:
            self.products.insert(self.output)
        return "\n".join(self.output)

    def new_buffer_layouts(self):
        """The record of the emitted kernel buffers, which are marked with the layout of the source language."""
        return EmittedBufferLayouts("HIP")

    def refuse_incomplete_record_values(self, ast_node):
        """Refuse a by-value use of a record that is declared without a body but not yet completed.

        A record is incomplete from ``struct Never;`` until its closing brace (C11 6.7.2.3), so a member,
        local, global or function parameter of that type that comes before the body, or in a program that
        never gives one, has no size and the C family compilers reject it. A pointer or reference to it, and
        the parameter of a prototype, are fine.
        """
        forward_declared = set()
        completed = set()
        # Records whose body is being walked: a record is incomplete until its own closing brace too.
        open_bodies = set()
        words_to_skip = {
            "const",
            "volatile",
            "struct",
            "union",
            "class",
            "private",
            "__private",
        }

        def incomplete_record(vtype):
            if not isinstance(vtype, str):
                return None
            compact = vtype.replace(" ", "")
            if any(mark in compact for mark in ("*", "&", "ptr<")):
                return None
            words = [
                word
                for word in re.split(r"[\s\[]", vtype.split("[", 1)[0])
                if word and word not in words_to_skip
            ]
            if len(words) != 1:
                return None
            if words[0] in open_bodies or words[0] in forward_declared - completed:
                return words[0]
            return None

        def refuse(record, name, owner):
            context = f"the declaration of '{name}'"
            if owner:
                context += f" in '{owner}'"
            raise self.RECORD_SEMANTIC_ERROR("incomplete record type", record, context)

        def visit(current, owner):
            if isinstance(current, (list, tuple)):
                for item in current:
                    visit(item, owner)
                return
            if not hasattr(current, "__dict__") or isinstance(
                current, (str, int, float, bool)
            ):
                return
            if isinstance(current, StructNode):
                name = current.name
                if not getattr(current, "has_body", True):
                    if name and name not in completed:
                        forward_declared.add(name)
                    return
                opened = bool(name) and name not in open_bodies
                if opened:
                    open_bodies.add(name)
                for member in current.members or []:
                    visit(member, name or owner)
                if opened:
                    open_bodies.discard(name)
                if name:
                    completed.add(name)
                return
            if isinstance(current, FunctionNode):
                owner = current.name or owner
                # A method body sees its record complete.
                enclosing = set(open_bodies)
                open_bodies.clear()
                if current.body is not None:
                    for param in current.params or []:
                        if isinstance(param, dict):
                            record = incomplete_record(param.get("type"))
                            if record is not None:
                                refuse(record, param.get("name"), owner)
                visit(current.body, owner)
                open_bodies.update(enclosing)
                return
            if isinstance(current, VariableNode):
                record = incomplete_record(current.vtype)
                if record is not None:
                    refuse(record, current.name, owner)
            for value in vars(current).values():
                if isinstance(value, (list, tuple)) or hasattr(value, "__dict__"):
                    visit(value, owner)

        visit(getattr(ast_node, "statements", ast_node), None)

    def collect_resource_object_type_hints(self, node, declared_names=None):
        hints = {}
        variable_types = declared_variable_types(node)

        def collect(current):
            if current is None:
                return
            if isinstance(current, (list, tuple)):
                for item in current:
                    collect(item)
                return
            if isinstance(current, dict):
                for item in current.values():
                    collect(item)
                return
            if isinstance(current, (str, int, float, bool)):
                return
            if not hasattr(current, "__dict__"):
                return

            if isinstance(current, FunctionCallNode):
                hint = self.get_resource_object_call_hint(current.name, current.args)
                if hint is not None:
                    arg_index, resource_type = hint
                    if len(current.args) > arg_index:
                        self.add_resource_object_type_hint(
                            hints,
                            self.get_resource_object_expression_name(
                                current.args[arg_index]
                            ),
                            resource_type,
                        )
                self.collect_callee_resource_hints(hints, current)
                # A global surface's element is merged over the whole program instead.
                self.collect_surface_element_hint(
                    hints, current, variable_types, declared_names
                )

            for value in vars(current).values():
                collect(value)

        collect(node)
        for name in declared_names or []:
            hints.setdefault(name, None)
            # A local name hides the element of a global surface of the same name.
            hints.setdefault(SurfaceElementKey(name), None)
        return hints

    def collect_global_resource_object_type_hints_from_function(
        self, node, global_names, hints
    ):
        local_names = self.collect_declared_variable_names(node)
        variable_types = {
            **self.global_surface_variable_types,
            **declared_variable_types(node),
        }
        surface_names = set(global_names) - set(local_names)

        def collect(current):
            if current is None:
                return
            if isinstance(current, (list, tuple)):
                for item in current:
                    collect(item)
                return
            if isinstance(current, dict):
                for item in current.values():
                    collect(item)
                return
            if isinstance(current, (str, int, float, bool)):
                return
            if not hasattr(current, "__dict__"):
                return

            if isinstance(current, FunctionCallNode):
                hint = self.get_resource_object_call_hint(current.name, current.args)
                if hint is not None:
                    arg_index, resource_type = hint
                    if len(current.args) > arg_index:
                        name = self.get_resource_object_expression_name(
                            current.args[arg_index]
                        )
                        if name in global_names and name not in local_names:
                            self.add_resource_object_type_hint(
                                hints, name, resource_type
                            )
                self.collect_surface_element_hint(
                    hints, current, variable_types, surface_names
                )

            for value in vars(current).values():
                collect(value)

        collect(getattr(node, "body", []))

    def collect_declared_variable_names(self, node):
        names = set()
        for param in getattr(node, "params", []) or []:
            if isinstance(param, dict):
                name = param.get("name")
            else:
                name = getattr(param, "name", None)
            if name:
                names.add(name)

        def collect(current):
            if current is None:
                return
            if isinstance(current, (list, tuple)):
                for item in current:
                    collect(item)
                return
            if isinstance(current, dict):
                for item in current.values():
                    collect(item)
                return
            if isinstance(current, (str, int, float, bool)):
                return
            if not hasattr(current, "__dict__"):
                return

            if isinstance(current, VariableNode):
                names.add(current.name)

            for value in vars(current).values():
                collect(value)

        collect(getattr(node, "body", []))
        return names

    def emit_statement(self, stmt):
        """Render and append one converted statement."""
        if isinstance(stmt, list):
            for item in stmt:
                self.emit_statement(item)
            return
        if (
            isinstance(stmt, StructNode)
            and id(stmt) in self.function_local_record_node_ids
        ):
            return

        if self.emit_hip_runtime_call_statement(stmt):
            return
        if self.emit_thread_block_sync_statement(stmt):
            return

        result = self.visit(stmt)
        if isinstance(result, str) and result.strip():
            self.emit(f"{result};")

    def emit_thread_block_sync_statement(self, stmt):
        """Emit ``g.sync()`` or ``cg::sync(g)`` of a thread block as ``__syncthreads()``; as a value it is refused."""
        if not isinstance(stmt, FunctionCallNode):
            return False
        if isinstance(stmt.name, MemberAccessNode):
            member_base_name, _ = self.parse_cpp_template(stmt.name.member)
            member_name = (
                self.cooperative_group_base_name(member_base_name) or stmt.name.member
            )
            if member_name != "sync" or stmt.args:
                return False
            group = stmt.name.object
        elif isinstance(stmt.name, str) and len(stmt.args) == 1:
            base_call_name, _ = self.parse_cpp_template(stmt.name)
            if self.cooperative_group_base_name(base_call_name) != "sync":
                return False
            group = stmt.args[0]
        else:
            return False
        group_metadata = self.resolve_cooperative_group_metadata(group)
        if group_metadata is None or group_metadata["kind"] != "thread_block":
            return False
        self.emit_block_barrier()
        return True

    def emit_hip_runtime_call_statement(self, stmt):
        if not isinstance(stmt, FunctionCallNode):
            return False
        if self.is_user_defined_function(stmt.name):
            return False

        sine_cosine = sine_cosine_statements(self, stmt.name, stmt.args, UnaryOpNode)
        if sine_cosine is not None:
            for line in sine_cosine:
                self.emit(line)
            return True

        runtime_wrapper = self.format_hip_runtime_wrapper_expression(stmt)
        if runtime_wrapper is not None:
            comments, _ = runtime_wrapper
            for comment in comments:
                self.emit(comment)
            return True

        comments = self.format_hip_runtime_call(stmt)
        if comments is None:
            return False

        for comment in comments:
            self.emit(comment)
        return True

    def format_hip_runtime_call(self, node):
        """Describe a host runtime call as comments; in device code the call is refused and described by none."""
        comments = self.describe_hip_runtime_call(node)
        if comments is not None and self.in_device_code:
            self.refuse_device_runtime_call(f"runtime call {node.name}()")
            return []
        return comments

    def refuse_device_runtime_call(self, what):
        """Refuse a HIP runtime call or kernel launch made from device code."""
        return self.refuse_import(
            f"HIP {what} in device code: CrossGL kernels have no device-side runtime (allocation, memory "
            "operations, streams or launches); only the host can perform it",
            "0",
        )

    def describe_hip_runtime_call(self, node):
        args = [self.visit_runtime_argument_expression(arg) for arg in node.args]
        name = node.name

        for describe in (
            self.describe_hip_memory_allocation_call,
            self.describe_hip_virtual_memory_call,
            self.describe_hip_memory_copy_call,
            self.describe_hip_driver_memory_call,
            self.describe_hip_launch_call,
            self.describe_hip_stream_call,
            self.describe_hip_device_call,
            self.describe_hip_module_call,
            self.describe_hip_texture_reference_call,
            self.describe_hip_library_call,
        ):
            comments = describe(node, name, args)
            if comments is not None:
                return comments

        rtc_comments = self.format_hip_rtc_runtime_call(name, node.args, args)
        if rtc_comments is not None:
            return rtc_comments

        interop_comments = self.format_hip_interop_runtime_call(name, node.args, args)
        if interop_comments is not None:
            return interop_comments

        driver_comments = self.format_hip_driver_runtime_call(name, node.args, args)
        if driver_comments is not None:
            return driver_comments

        graph_comments = self.format_hip_graph_runtime_call(name, node.args, args)
        if graph_comments is not None:
            return graph_comments

        if name in {"hipCreateTextureObject", "hipTexObjectCreate"}:
            if len(args) >= 4:
                output = self.format_runtime_pointer_target(node.args[0])
                return [
                    f"// HIP texture object create: {output}, resource: {args[1]}, "
                    f"texture desc: {args[2]}, resource view: {args[3]}"
                ]
        elif name in {"hipDestroyTextureObject", "hipTexObjectDestroy"}:
            if args:
                return [f"// HIP texture object destroy: {args[0]}"]
        elif name in {
            "hipGetTextureObjectResourceDesc",
            "hipTexObjectGetResourceDesc",
        }:
            if len(args) >= 2:
                output = self.format_runtime_raw_output_target(node.args[0])
                output_name = self.get_runtime_pointer_target_name(node.args[0])
                if output_name is not None:
                    self.register_member_query_sources(
                        output_name,
                        {
                            member: f"textureObject.resourceDesc.{member}({args[1]})"
                            for member in (
                                self.HIP_RESOURCE_DESCRIPTOR_MEMBERS
                                | self.HIP_RESOURCE_DESCRIPTOR_NESTED_MEMBERS
                            )
                        },
                    )
                return [
                    f"// HIP texture object get resource desc: output: {output}, "
                    f"texture: {args[1]}"
                ]
        elif name in {"hipGetTextureObjectTextureDesc", "hipTexObjectGetTextureDesc"}:
            if len(args) >= 2:
                output = self.format_runtime_raw_output_target(node.args[0])
                output_name = self.get_runtime_pointer_target_name(node.args[0])
                if output_name is not None:
                    self.register_member_query_sources(
                        output_name,
                        {
                            member: f"textureObject.textureDesc.{member}({args[1]})"
                            for member in (
                                self.HIP_TEXTURE_DESCRIPTOR_MEMBERS
                                | self.HIP_TEXTURE_DESCRIPTOR_INDEXED_MEMBERS
                            )
                        },
                    )
                return [
                    f"// HIP texture object get texture desc: output: {output}, "
                    f"texture: {args[1]}"
                ]
        elif name in {
            "hipGetTextureObjectResourceViewDesc",
            "hipTexObjectGetResourceViewDesc",
        }:
            if len(args) >= 2:
                output = self.format_runtime_raw_output_target(node.args[0])
                output_name = self.get_runtime_pointer_target_name(node.args[0])
                if output_name is not None:
                    self.register_member_query_sources(
                        output_name,
                        {
                            member: (
                                f"textureObject.resourceViewDesc.{member}({args[1]})"
                            )
                            for member in self.HIP_RESOURCE_VIEW_DESCRIPTOR_MEMBERS
                        },
                    )
                return [
                    f"// HIP texture object get resource view desc: output: {output}, "
                    f"texture: {args[1]}"
                ]
        elif name == "hipGetChannelDesc":
            if len(args) >= 2:
                output = self.format_runtime_raw_output_target(node.args[0])
                output_name = self.get_runtime_pointer_target_name(node.args[0])
                if output_name is not None:
                    self.register_member_query_sources(
                        output_name,
                        {
                            member: f"array.channelDesc.{member}({args[1]})"
                            for member in self.HIP_CHANNEL_DESCRIPTOR_MEMBERS
                        },
                    )
                return [f"// HIP get channel desc: output: {output}, array: {args[1]}"]
        elif name == "hipCreateSurfaceObject":
            if len(args) >= 2:
                output = self.format_runtime_pointer_target(node.args[0])
                return [f"// HIP surface object create: {output}, resource: {args[1]}"]
        elif name == "hipGetSurfaceObjectResourceDesc":
            if len(args) >= 2:
                output = self.format_runtime_pointer_target(node.args[0])
                return [
                    "// HIP surface object resource descriptor query not supported "
                    f"by HIP runtime: surface: {args[1]}, output: {output}"
                ]
        elif name == "hipDestroySurfaceObject":
            if args:
                return [f"// HIP surface object destroy: {args[0]}"]

        return None

    def format_hip_graph_runtime_call(self, name, raw_args, args):
        for describe in (
            self.describe_hip_graph_capture_and_driver_node_call,
            self.describe_hip_graph_node_creation_call,
            self.describe_hip_graph_topology_call,
            self.describe_hip_graph_execution_call,
            self.describe_hip_graph_event_and_resource_call,
        ):
            comments = describe(name, raw_args, args)
            if comments is not None:
                return comments
        return None

    def format_hip_runtime_expression_call(self, node, args):
        """A host runtime query's value, with a comment naming the query; in device code it is refused."""
        value = self.describe_hip_runtime_expression_call(node, args)
        if value is not None and self.in_device_code:
            return self.refuse_device_runtime_call(f"runtime call {node.name}()")
        return value

    def describe_hip_runtime_expression_call(self, node, args):
        name = node.name
        if name == "hipGetErrorString" and args:
            return f'/* HIP error string: {args[0]} */ ""'
        if name == "hipGetErrorName" and args:
            return f'/* HIP error name: {args[0]} */ ""'
        if name == "hiprtcGetErrorString" and args:
            return f'/* HIPRTC error string: {args[0]} */ ""'
        if name == "hipApiName" and args:
            return f'/* HIP API name: {args[0]} */ ""'
        if name == "hipKernelNameRef" and args:
            return f'/* HIP kernel name for function: {args[0]} */ ""'
        if name == "hipKernelNameRefByPtr" and len(args) >= 2:
            return (
                f"/* HIP kernel name for host function: {args[0]}, "
                f'stream: {args[1]} */ ""'
            )
        if name == "hipGetStreamDeviceId" and args:
            return f"/* HIP stream device id: {args[0]} */ 0"

        return self.format_hip_runtime_status_inline_expression(node)

    def visit_HipProgramNode(self, node):
        """Render a HIP program AST as a CrossGL shader block."""
        self.emit("// HIP to CrossGL conversion")
        has_kernel = any(
            isinstance(stmt, FunctionNode)
            and "__global__" in getattr(stmt, "qualifiers", [])
            for stmt in node.statements
        )

        for stmt in node.statements:
            if isinstance(stmt, FunctionNode):
                if getattr(stmt, "body", None) is None:
                    # A prototype: CrossGL declares each function once, at its definition, and the generators
                    # declare a function ahead of an earlier caller where the target needs it.
                    continue
                if self.is_generated_matrix_helper_function(stmt):
                    continue
                if hasattr(stmt, "qualifiers") and "__global__" in getattr(
                    stmt, "qualifiers", []
                ):
                    self.emit_function_local_record_definitions(stmt)
                    self.emit(f"// Kernel: {stmt.name}")
                    self.visit_kernel_as_compute_shader(stmt)
                else:
                    if has_kernel and stmt.name == "main":
                        continue
                    self.emit_function_local_record_definitions(stmt)
                    self.emit(f"// Function: {stmt.name}")
                    self.visit(stmt)
                self.emit("")
            elif isinstance(stmt, StructNode):
                if self.is_generated_matrix_helper_struct(stmt):
                    continue
                self.visit(stmt)
                self.emit("")
            elif isinstance(stmt, EnumNode):
                self.visit(stmt)
                self.emit("")
            elif isinstance(stmt, VariableNode):
                self.namespace_scope_variable = True
                try:
                    self.visit(stmt)
                finally:
                    self.namespace_scope_variable = False
                self.emit("")
            elif isinstance(stmt, TypeAliasNode):
                self.visit(stmt)
                self.emit("")
            else:
                self.visit(stmt)

    def format_preprocessor_content(self, content):
        text = str(content).strip()
        compact = text.replace(" ", "")
        if compact.startswith("<") and compact.endswith(">"):
            return compact
        return text

    def visit_FunctionNode(self, node):
        """Render a HIP function node as a CrossGL function, tracking whether its body is device code."""
        previous = self.in_device_code
        self.in_device_code = previous or "__device__" in (
            getattr(node, "qualifiers", None) or []
        )
        try:
            return self.render_function_node(node)
        finally:
            self.in_device_code = previous

    def render_function_node(self, node):
        """Render a HIP function node as a CrossGL function."""
        raw_return_type = node.return_type if hasattr(node, "return_type") else "void"
        self.validate_record_layout_use(
            self.record_definition_from_type(raw_return_type),
            f"return type of function '{getattr(node, 'name', '')}'",
        )
        return_type = self.convert_hip_type_to_crossgl(raw_return_type)

        self.push_resource_object_hint_scope(self.function_resource_hints(node))
        self.push_variable_type_scope()
        self.push_identifier_name_scope()
        for parameter in template_parameters(node) or []:
            # A template value parameter hides a namespace constant of its name.
            self.integer_constants.declare(parameter.name)
        try:
            params = []
            group_parameters = (
                self.group_parameters.dropped(node) if self.group_parameters else {}
            )

            if hasattr(node, "params") and node.params:
                for index, param in enumerate(node.params):
                    if index in group_parameters:
                        # A block or tile handle: the body reads it from the invocation built-ins.
                        continue
                    param_name = (
                        param.get("name", "param")
                        if isinstance(param, dict)
                        else getattr(param, "name", "param")
                    ) or f"_param{index}"
                    raw_type = (
                        param.get("type", "int")
                        if isinstance(param, dict)
                        else getattr(param, "vtype", "int")
                    )
                    param_type = self.surface_declaration_type(
                        self.convert_hip_variable_type_to_crossgl(raw_type, param_name),
                        param_name,
                    )
                    parameter_record = self.record_definition_from_type(raw_type)
                    self.validate_record_layout_use(
                        parameter_record, f"parameter '{param_name}'"
                    )
                    self.register_union_object_declaration(
                        param_name, parameter_record, param
                    )
                    self.register_union_indirect_object(
                        param_name, raw_type, parameter_record
                    )
                    output_name = self.register_identifier_name(param_name)
                    self.register_vector1_name(param_name, raw_type)
                    self.register_variable_type(param_name, param_type)
                    if getattr(self, "reference_parameters", None) is None:
                        self.reference_parameters = ReferenceParameters(None)
                    mode = self.reference_parameters.mode(node, index)
                    default = parameter_default_suffix(
                        self, node.name, param_name, param, "HIP"
                    )
                    params.append(
                        f"{mode} {param_type} {output_name}{default}"
                        if mode
                        else f"{param_type} {output_name}{default}"
                    )

            param_str = ", ".join(params)
            function_name = self.format_function_declaration_name(node.name)
            if function_requires_no_contraction(
                node, file_scope_off=self.fp_contract_file_scope_off
            ):
                self.emit(PRECISE_FUNCTION_ATTRIBUTE)
            prefix = generic_prefix(
                self,
                node,
                "HIP",
                self.convert_hip_type_to_crossgl,
                f"{return_type} {param_str}",
            )
            if id(node) in self.host_functions:
                self.emit(HOST_FUNCTION_ATTRIBUTE)
            self.emit(f"{prefix}{return_type} {function_name}({param_str}) {{")

            self.indent_level += 1
            self.push_packed_argument_scope()
            self.push_type_alias_scope()
            self.push_unique_ptr_scope()
            self.push_cooperative_group_scope()
            if hasattr(node, "params") and node.params:
                for param in node.params:
                    self.register_unique_ptr_parameter(param)
                    self.register_cooperative_group_parameter(param)
                for index, metadata in group_parameters.items():
                    param = node.params[index]
                    self.register_cooperative_group_name(
                        (
                            param.get("name", "")
                            if isinstance(param, dict)
                            else param.name
                        ),
                        metadata,
                    )
            if hasattr(node, "body") and node.body:
                try:
                    self.function_body_depth += 1
                    if isinstance(node.body, list):
                        for stmt in node.body:
                            self.emit_statement(stmt)
                    else:
                        self.emit_statement(node.body)
                finally:
                    self.function_body_depth -= 1
                    self.pop_cooperative_group_scope()
                    self.pop_unique_ptr_scope()
                    self.pop_type_alias_scope()
                    self.pop_packed_argument_scope()
                    self.indent_level -= 1
            else:
                self.pop_cooperative_group_scope()
                self.pop_unique_ptr_scope()
                self.pop_type_alias_scope()
                self.pop_packed_argument_scope()
                self.indent_level -= 1
        finally:
            self.pop_identifier_name_scope()
            self.pop_variable_type_scope()
            self.pop_resource_object_hint_scope()

        self.emit("}")

    def visit_kernel_as_compute_shader(self, kernel):
        """Render a HIP ``__global__`` kernel as a CrossGL compute entry point; its body is device code."""
        previous = self.in_device_code
        self.in_device_code = True
        try:
            return self.render_kernel_as_compute_shader(kernel)
        finally:
            self.in_device_code = previous

    def render_kernel_as_compute_shader(self, kernel):
        """Render a HIP kernel as a CrossGL compute shader block."""
        for attribute in getattr(kernel, "attributes", []) or []:
            attribute_text = str(attribute)
            if attribute_text.startswith("__launch_bounds__"):
                bounds = attribute_text[len("__launch_bounds__") :]
                self.emit(f"// HIP launch bounds: {bounds}")
                continue

            flat_work_group_size = re.search(
                r"amdgpu_flat_work_group_size\((.*?)\)", attribute_text
            )
            if flat_work_group_size:
                bounds = re.sub(r"\s*,\s*", ", ", flat_work_group_size.group(1))
                self.emit(f"// HIP AMDGPU flat work group size: ({bounds})")

        self.emit("@compute")
        if function_requires_no_contraction(
            kernel, file_scope_off=self.fp_contract_file_scope_off
        ):
            self.emit(PRECISE_FUNCTION_ATTRIBUTE)
        written = self.format_function_declaration_name(kernel.name)
        self.emit(f"@{stage_entry_attribute(kernel.name, written)}")
        self.emit(
            kernel_workgroup_size_attribute(self.threadgroup_size, whole_groups=True)
        )

        params = []
        value_params = []  # (type, index) of the values the host passes by value
        buffer_params = (
            {}
        )  # index in params -> (context, element type) of a buffer parameter
        self.push_resource_object_hint_scope(self.function_resource_hints(kernel))
        self.push_variable_type_scope()
        self.push_identifier_name_scope()
        try:
            if hasattr(kernel, "params") and kernel.params:
                for index, param in enumerate(kernel.params):
                    if isinstance(param, dict):
                        raw_type = param.get("type", "int")
                        param_name = param.get("name", "param")
                    else:
                        raw_type = getattr(param, "vtype", "int")
                        param_name = getattr(param, "name", "param")
                    param_name = param_name or f"_param{index}"
                    parameter_record = self.record_definition_from_type(raw_type)
                    self.validate_record_layout_use(
                        parameter_record, f"parameter '{param_name}'"
                    )
                    self.validate_record_kernel_parameter_semantics(
                        raw_type, parameter_record, f"parameter '{param_name}'"
                    )
                    self.register_union_object_declaration(
                        param_name, parameter_record, param
                    )
                    self.register_union_indirect_object(
                        param_name, raw_type, parameter_record
                    )

                    if "*" in raw_type:
                        element_type = self.convert_hip_pointer_element_type(raw_type)
                        output_name = self.register_identifier_name(param_name)
                        self.register_variable_type(
                            param_name, f"array<{element_type}>"
                        )
                        access = (
                            "read"
                            if self.is_readonly_pointer_type(raw_type)
                            else "read_write"
                        )
                        buffer_params[len(params)] = (
                            f"HIP kernel {kernel.name} parameter {param_name}",
                            element_type,
                        )
                        params.append(
                            f"{buffer_memory_attributes(raw_type)}"
                            f"@group(0) @binding({self.global_resource_binding_count + len(params)}) "
                            f"var<storage, {access}> "
                            f"{output_name}: array<{element_type}>"
                        )
                    else:
                        param_type = self.surface_declaration_type(
                            self.convert_hip_variable_type_to_crossgl(
                                raw_type, param_name
                            ),
                            param_name,
                        )
                        output_name = self.register_identifier_name(param_name)
                        self.register_vector1_name(param_name, raw_type)
                        self.register_variable_type(param_name, param_type)
                        if self.is_crossgl_scalar_type(param_type):
                            params.append(
                                f"@group(0) @binding({self.global_resource_binding_count + len(params)}) "
                                f"var<uniform> {output_name}: {param_type}"
                            )
                        else:
                            value_params.append((param_type, len(params)))
                            params.append(f"{param_type} {output_name}")

            kernel_name = self.format_function_declaration_name(
                kernel.name, kernel=True
            )
            self.emit(f"fn {kernel_name}(")
            self.indent_level += 1
            layouts = getattr(self, "emitted_buffer_layouts", None)
            if layouts is not None:
                layouts.kernel_arguments(
                    f"HIP kernel {kernel.name}'s arguments",
                    [(kind, len(self.output) + index) for kind, index in value_params],
                )
            for i, param in enumerate(params):
                if layouts is not None and i in buffer_params:
                    layouts.buffer(*buffer_params[i], len(self.output))
                if i == len(params) - 1:
                    self.emit(f"{param}")
                else:
                    self.emit(f"{param},")
            self.indent_level -= 1
            self.emit(") {")

            self.indent_level += 1
            if hasattr(kernel, "body") and kernel.body:
                self.push_packed_argument_scope()
                self.push_type_alias_scope()
                self.push_unique_ptr_scope()
                self.push_cooperative_group_scope()
                if hasattr(kernel, "params") and kernel.params:
                    for param in kernel.params:
                        self.register_unique_ptr_parameter(param)
                        self.register_cooperative_group_parameter(param)
                try:
                    self.function_body_depth += 1
                    if isinstance(kernel.body, list):
                        for stmt in kernel.body:
                            self.emit_statement(stmt)
                    else:
                        self.emit_statement(kernel.body)
                finally:
                    self.function_body_depth -= 1
                    self.pop_cooperative_group_scope()
                    self.pop_unique_ptr_scope()
                    self.pop_type_alias_scope()
                    self.pop_packed_argument_scope()

            self.indent_level -= 1
            self.emit("}")
        finally:
            self.pop_identifier_name_scope()
            self.pop_variable_type_scope()
            self.pop_resource_object_hint_scope()

    def visit_KernelLaunchNode(self, node):
        kernel_name = (
            node.kernel_name
            if isinstance(node.kernel_name, str)
            else self.visit(node.kernel_name)
        )
        if self.in_device_code:
            self.refuse_device_runtime_call(f"kernel launch {kernel_name}<<<...>>>")
            return
        config = [self.visit(node.blocks), self.visit(node.threads)]
        if node.shared_mem is not None:
            config.append(self.visit(node.shared_mem))
        if node.stream is not None:
            config.append(self.visit(node.stream))

        self.emit(f"// Kernel launch: {kernel_name}<<<{', '.join(config)}>>>()")
        if node.args:
            args = self.resolve_packed_launch_args(node.args)
            args_str = ", ".join([self.format_kernel_launch_arg(arg) for arg in args])
            self.emit(f"// Arguments: {args_str}")

    def format_hip_timer_intrinsic_call(self, function_name, args):
        if isinstance(function_name, str) and function_name.startswith("::"):
            function_name = function_name[2:]

        if function_name not in {"clock", "clock64", "wall_clock64"}:
            return None

        if args:
            return self.refuse_import(
                f"HIP device timer {function_name}({', '.join(args)}) takes no arguments",
                "0",
            )
        # clock64() and clock() both return __clock64(), the shader cycle counter (s_memtime) as a long long
        # (hip/amd_detail/amd_device_functions.h); CrossGL's clockARB() is that counter (HIP output writes it as
        # clock64()). wall_clock64() reads the constant-rate counter, CrossGL's clockRealtimeEXT() (HIP C++ language
        # extensions, "Timer functions").
        if function_name == "wall_clock64":
            return "i64(clockRealtimeEXT())"
        return "i64(clockARB())"

    def format_hip_load_cache_intrinsic_call(
        self, function_name, raw_args, formatted_args
    ):
        if isinstance(function_name, str) and function_name.startswith("::"):
            function_name = function_name[2:]

        if function_name not in {
            "__ldca",
            "__ldcg",
            "__ldcs",
            "__ldcv",
            "__ldg",
            "__ldlu",
        }:
            return None

        if (
            len(raw_args) == 1
            and isinstance(raw_args[0], UnaryOpNode)
            and raw_args[0].op == "&"
        ):
            return self.visit(raw_args[0].operand)

        if len(raw_args) == 1:
            return f"(*{formatted_args[0]})"

        return self.refuse_import(
            f"HIP load cache intrinsic {function_name}({', '.join(formatted_args)}): CrossGL loads take one "
            "address",
            "0",
        )

    def format_hip_warp_intrinsic_call(self, function_name, args):
        if isinstance(function_name, str) and function_name.startswith("::"):
            function_name = function_name[2:]

        if function_name in {"__activemask", "__ballot_sync"}:
            return self.format_unsupported_hip_warp_intrinsic(function_name, args)

        # __lane_id() is the lane's index in its wavefront (hip/amd_detail/amd_device_functions.h), the subgroup
        # invocation index that warpSize, imported as the subgroup size, counts.
        if function_name == "__lane_id" and not args:
            return "WaveGetLaneIndex()"

        if function_name in {"__any", "__all"}:
            if len(args) != 1:
                return self.format_unsupported_hip_warp_intrinsic(function_name, args)
            predicate = self.format_wave_predicate(args[0])
            if function_name == "__any":
                return f"(WaveActiveAnyTrue({predicate}) ? 1 : 0)"
            return f"(WaveActiveAllTrue({predicate}) ? 1 : 0)"

        if function_name in {"__any_sync", "__all_sync"}:
            if len(args) != 2 or not self.is_full_or_active_warp_mask(args[0]):
                return self.format_unsupported_hip_warp_intrinsic(function_name, args)
            predicate = self.format_wave_predicate(args[1])
            if function_name == "__any_sync":
                return f"(WaveActiveAnyTrue({predicate}) ? 1 : 0)"
            return f"(WaveActiveAllTrue({predicate}) ? 1 : 0)"

        if function_name == "__shfl_sync":
            width_limit = self.hip_warp_shuffle_width_limit(args[3:] or None)
            if (
                len(args) not in {3, 4}
                or not self.is_full_or_active_warp_mask(args[0])
                or width_limit is None
            ):
                return self.format_unsupported_hip_warp_intrinsic(function_name, args)
            if width_limit == "WaveGetLaneCount()":
                return f"WaveReadLaneAt({args[1]}, {args[2]})"
            # HIP reads lane srcLane & (width - 1) of the caller's width-lane segment (HIP __shfl).
            return (
                f"WaveReadLaneAt({args[1]}, ((WaveGetLaneIndex() - "
                f"(WaveGetLaneIndex() % {width_limit})) + (({args[2]}) & ({width_limit} - 1))))"
            )

        if function_name in {"__shfl_up_sync", "__shfl_down_sync"}:
            width_limit = self.hip_warp_shuffle_width_limit(args[3:] or None)
            if (
                len(args) not in {3, 4}
                or not self.is_full_or_active_warp_mask(args[0])
                or width_limit is None
            ):
                return self.format_unsupported_hip_warp_intrinsic(function_name, args)
            value, delta = args[1], args[2]
            # Lanes shift within their width-lane segment; a source lane outside it keeps the caller's value.
            segment_lane = (
                "WaveGetLaneIndex()"
                if width_limit == "WaveGetLaneCount()"
                else f"(WaveGetLaneIndex() % {width_limit})"
            )
            # Select the source lane first and read in every lane, as the
            # mask-less __shfl_up/__shfl_down below do: the source lane is
            # inactive in the lanes that take the other arm of ?: (#4569).
            if function_name == "__shfl_up_sync":
                return (
                    f"WaveReadLaneAt({value}, "
                    f"(({segment_lane} >= ({delta})) ? "
                    f"(WaveGetLaneIndex() - ({delta})) : WaveGetLaneIndex()))"
                )
            return (
                f"WaveReadLaneAt({value}, "
                f"((({segment_lane} + ({delta})) < {width_limit}) ? "
                f"(WaveGetLaneIndex() + ({delta})) : WaveGetLaneIndex()))"
            )

        if function_name == "__shfl_xor_sync":
            width_limit = self.hip_warp_shuffle_width_limit(args[3:] or None)
            if (
                len(args) not in {3, 4}
                or not self.is_full_or_active_warp_mask(args[0])
                or width_limit is None
            ):
                return self.format_unsupported_hip_warp_intrinsic(function_name, args)
            if width_limit == "WaveGetLaneCount()":
                return (
                    f"WaveReadLaneAt({args[1]}, " f"(WaveGetLaneIndex() ^ {args[2]}))"
                )
            # HIP __shfl_xor: a partner beyond the caller's width-lane segment reads the caller's own lane.
            partner = f"(WaveGetLaneIndex() ^ {args[2]})"
            segment_end = (
                f"((WaveGetLaneIndex() - (WaveGetLaneIndex() % {width_limit})) "
                f"+ {width_limit})"
            )
            return (
                f"WaveReadLaneAt({args[1]}, (({partner} < {segment_end}) ? "
                f"{partner} : WaveGetLaneIndex()))"
            )

        if function_name in {"__shfl", "__shfl_up", "__shfl_down", "__shfl_xor"}:
            # HIP's own (non-``_sync``) shuffle family takes the same
            # (value, lane/delta[, width]) arguments minus the mask. hipcc
            # 5.7.1 does not declare the ``_sync`` forms at all, so these are
            # the ones real kernels compile against.
            width_limit = self.hip_warp_shuffle_segment_width(args[2:] or None)
            if (
                len(args) == 3
                and width_limit is None
                and is_runtime_width(args[2])
                and is_repeatable(args[1])
                and is_repeatable(args[2])
            ):
                return runtime_width_shuffle(function_name, *args)
            if len(args) not in {2, 3} or width_limit is None:
                return self.format_unsupported_hip_warp_intrinsic(function_name, args)
            value, lane = args[0], args[1]
            if width_limit == "WaveGetLaneCount()":
                if function_name == "__shfl":
                    # HIP reads lane src & (width - 1), so a negative or
                    # out-of-range source lane still reads inside the wave
                    # (HIP __shfl). Handing the raw index to WaveReadLaneAt is
                    # undefined outside the subgroup.
                    return (
                        f"WaveReadLaneAt({value}, "
                        f"(({lane}) & (WaveGetLaneCount() - 1)))"
                    )
                if function_name == "__shfl_xor":
                    # The partner lane may leave the wave (HIP __shfl_xor
                    # returns the caller's own value there), so the index is
                    # selected before the read; ROCm returns 0 for a disabled
                    # source lane and the partner is inactive when it leaves.
                    partner = f"(WaveGetLaneIndex() ^ {lane})"
                    return (
                        f"WaveReadLaneAt({value}, "
                        f"(({partner} < WaveGetLaneCount()) ? {partner} "
                        f": WaveGetLaneIndex()))"
                    )
                # Select the source index first and read in every lane: the
                # shuffle must not sit in a branch, because the source lane is
                # inactive in the lanes that take the other arm.
                if function_name == "__shfl_up":
                    return (
                        f"WaveReadLaneAt({value}, "
                        f"((WaveGetLaneIndex() >= ({lane})) ? "
                        f"(WaveGetLaneIndex() - ({lane})) : WaveGetLaneIndex()))"
                    )
                return (
                    f"WaveReadLaneAt({value}, "
                    f"(((WaveGetLaneIndex() + ({lane})) < WaveGetLaneCount()) ? "
                    f"(WaveGetLaneIndex() + ({lane})) : WaveGetLaneIndex()))"
                )
            # A width splits the wave into width-lane segments: __shfl reads
            # the same offset inside the caller's segment, and the up/down/xor
            # forms return the caller's own value when the source lane leaves
            # it (HIP __shfl family). These are the same expressions the _sync
            # family uses.
            segment_lane = f"(WaveGetLaneIndex() % {width_limit})"
            segment_base = (
                f"(WaveGetLaneIndex() - (WaveGetLaneIndex() % {width_limit}))"
            )
            if function_name == "__shfl":
                return (
                    f"WaveReadLaneAt({value}, ({segment_base} + "
                    f"(({lane}) & ({width_limit} - 1))))"
                )
            if function_name == "__shfl_up":
                return (
                    f"WaveReadLaneAt({value}, "
                    f"(({segment_lane} >= ({lane})) ? "
                    f"(WaveGetLaneIndex() - ({lane})) : WaveGetLaneIndex()))"
                )
            if function_name == "__shfl_down":
                return (
                    f"WaveReadLaneAt({value}, "
                    f"((({segment_lane} + ({lane})) < {width_limit}) ? "
                    f"(WaveGetLaneIndex() + ({lane})) : WaveGetLaneIndex()))"
                )
            partner = f"(WaveGetLaneIndex() ^ {lane})"
            segment_end = f"({segment_base} + {width_limit})"
            return (
                f"WaveReadLaneAt({value}, (({partner} < {segment_end}) ? "
                f"{partner} : WaveGetLaneIndex()))"
            )

        if function_name in {"__ballot", "__ballot64"}:
            if len(args) != 1 or not is_repeatable(args[0]):
                return self.format_unsupported_hip_warp_intrinsic(function_name, args)
            return ballot_mask(self.format_wave_predicate(args[0]))

        return None

    def format_unsupported_hip_warp_intrinsic(self, function_name, args):
        return self.refuse_import(
            f"HIP warp intrinsic {function_name}({', '.join(args)}) has no CrossGL form",
            "0",
        )

    def format_cooperative_group_member_call(self, group_metadata, member, args):
        group_kind = group_metadata["kind"]
        member_base_name, _ = self.parse_cpp_template(member)
        member_name = self.cooperative_group_base_name(member_base_name) or member
        # A thread block's sync() is a statement (emit_thread_block_sync_statement); as a value it is refused below.
        if group_kind == "thread_block" and not args:
            if member_name == "thread_rank":
                return "gl_LocalInvocationIndex"
            if member_name in {"size", "num_threads"}:
                return self.format_thread_block_size_expression()
            if member_name == "thread_index":
                return "gl_LocalInvocationID"
            # group_dim() is the legacy name of dim_threads(); group_index() is blockIdx.
            if member_name in {"dim_threads", "group_dim"}:
                return "gl_WorkGroupSize"
            if member_name == "group_index":
                return "gl_WorkGroupID"

        if group_kind == "thread_block_tile" and not args:
            tile_size = group_metadata.get("tile_size")
            if member_name in {"size", "num_threads"} and tile_size:
                return tile_size
            if member_name == "thread_rank" and tile_in_block(group_metadata):
                return f"(gl_LocalInvocationIndex % {tile_size})"
            meta_group = tile_meta_group(
                group_metadata, member_name, self.format_thread_block_size_expression()
            )
            if meta_group is not None:
                return meta_group

        if group_kind == "thread_block_tile" and member_name in {
            "shfl",
            "shfl_down",
            "shfl_up",
            "shfl_xor",
        }:
            return self.format_cooperative_group_tile_shuffle(
                group_metadata, member_name, args
            )

        if member_name in {"thread_rank", "size", "num_threads"}:
            return self.format_unsupported_cooperative_group_expression(
                group_kind, member_name
            )
        if member_name in {"thread_index", "dim_threads"}:
            return self.format_unsupported_cooperative_group_expression(
                group_kind, member_name, "vec3<u32>(0, 0, 0)"
            )
        return self.refuse_import(
            f"HIP cooperative_groups {group_kind}.{member_name} has no CrossGL form"
        )

    def format_cooperative_group_tile_shuffle(
        self, group_metadata, member_name, raw_args
    ):
        args = [self.visit(arg) for arg in raw_args]
        if len(args) != 2:
            return self.format_unsupported_cooperative_group_expression(
                group_metadata["kind"], member_name
            )

        value, lane_arg = args
        tile_size = group_metadata.get("tile_size")
        if not tile_size:
            return self.format_unsupported_cooperative_group_expression(
                group_metadata["kind"], member_name
            )

        lane = "WaveGetLaneIndex()"
        local_lane = f"({lane} % {tile_size})"
        if member_name == "shfl":
            source_lane = f"(({lane} - {local_lane}) + {lane_arg})"
            return f"WaveReadLaneAt({value}, {source_lane})"
        # The shuffle runs in every lane and only its source lane is selected; a
        # source outside the tile reads the caller's own lane (#4569).
        if member_name == "shfl_down":
            return (
                f"WaveReadLaneAt({value}, "
                f"((({local_lane} + ({lane_arg})) < {tile_size}) ? "
                f"({lane} + ({lane_arg})) : {lane}))"
            )
        if member_name == "shfl_up":
            return (
                f"WaveReadLaneAt({value}, "
                f"(({local_lane} >= ({lane_arg})) ? "
                f"({lane} - ({lane_arg})) : {lane}))"
            )

        source_local_lane = f"({local_lane} ^ ({lane_arg}))"
        source_lane = f"(({lane} - {local_lane}) + {source_local_lane})"
        return (
            f"WaveReadLaneAt({value}, "
            f"(({source_local_lane} < {tile_size}) ? {source_lane} : {lane}))"
        )

    def format_unsupported_cooperative_group_expression(
        self, group_kind, member, fallback="0"
    ):
        return self.refuse_import(
            f"HIP cooperative_groups {group_kind}.{member} has no CrossGL form",
            fallback,
        )

    def format_hip_sync_vote_intrinsic_call(self, function_name, args):
        if isinstance(function_name, str) and function_name.startswith("::"):
            function_name = function_name[2:]

        if function_name not in {
            "__syncthreads_count",
            "__syncthreads_and",
            "__syncthreads_or",
        }:
            return None

        if len(args) != 1:
            return self.refuse_import(
                f"HIP block-wide sync vote {function_name}({', '.join(args)}) takes one predicate",
                "0",
            )
        return self.block_votes.call(function_name, self.format_wave_predicate(args[0]))

    def format_unsupported_hip_resource_expression(self, kind, member, fallback):
        return self.refuse_import(f"HIP {kind}.{member} has no CrossGL form", fallback)

    def scale_hip_surface_byte_offset(self, raw_offset, element_size, function_name):
        """Scale a HIP surface x byte offset down to a texel coordinate.

        HIP surface functions take x as a byte offset while CrossGL ``imageLoad``/``imageStore`` take a texel
        coordinate, so the offset is divided by the element size. The quotient is folded when the offset is
        provably a multiple of the element size (``x * 4 + 4`` with a 4-byte element becomes ``x + 1``). Anything
        else is refused: passing an unscaled byte offset through would silently address the wrong texel.
        """
        divided = self.divide_surface_byte_offset(raw_offset, element_size, None)
        if divided is not None:
            return divided[0]
        offset_text = self.visit(raw_offset) if raw_offset is not None else "?"
        raise HipSurfaceByteOffsetError(
            f"{function_name} x byte offset {offset_text} is not provably a multiple "
            f"of the {element_size}-byte surface element; write the offset as a "
            "multiple of the element size, for example x * sizeof(T)"
        )

    def visit_NewNode(self, node):
        placement_args = getattr(node, "placement_args", None)
        if placement_args is not None:
            target_type = self.convert_hip_type_to_crossgl(node.target_type)
            args = ", ".join(self.visit(arg) for arg in node.args)
            placement = ", ".join(self.visit(arg) for arg in placement_args)
            fallback = self.visit(placement_args[0]) if placement_args else "nullptr"
            return self.refuse_import(
                f"HIP placement new({placement}) {target_type}({args}): CrossGL has no object construction "
                "in place",
                fallback,
            )

        target_type = self.convert_hip_type_to_crossgl(node.target_type)
        if node.is_array:
            size = self.visit(node.size) if node.size is not None else ""
            if self.in_device_code:
                return self.refuse_import(
                    f"HIP new[] {target_type}({size}): CrossGL has no device heap",
                    "0",
                )
            return f"new_array<{target_type}>({size})"

        args = ", ".join(self.visit(arg) for arg in node.args)
        if self.in_device_code:
            return self.refuse_import(
                f"HIP new {target_type}({args}): CrossGL has no device heap",
                "0",
            )
        return f"new<{target_type}>({args})"

    def get_member_query_path(self, node):
        path = []

        def collect(current):
            if isinstance(current, str):
                return current
            if isinstance(current, MemberAccessNode):
                if getattr(current, "is_pointer", False):
                    return None
                root = collect(current.object)
                if root is None:
                    return None
                path.append(current.member)
                return root
            if isinstance(current, ArrayAccessNode):
                root = collect(current.array)
                if root is None:
                    return None
                index = self.format_member_query_index(current.index)
                if index is None:
                    return None
                if path:
                    path[-1] = f"{path[-1]}[{index}]"
                else:
                    path.append(f"[{index}]")
                return root
            return None

        root_name = collect(node)
        if root_name is None or not path:
            return None
        return root_name, ".".join(path)

    def format_hip_device_attribute_read(self, name):
        if self.suppress_device_attribute_value_access != 0:
            return None

        source = self.lookup_device_attribute_source(name)
        if source is None:
            return None

        attribute_name, device_id = source
        return (
            f"(/* HIP device attribute: {attribute_name}, " f"device: {device_id} */ 0)"
        )

    def format_hip_device_query_read(self, name):
        if self.suppress_device_query_value_access != 0:
            return None

        source = self.lookup_device_query_source(name)
        if source is None:
            return None

        query_name, device_id = source
        if device_id is None:
            return f"(/* HIP device query: {query_name} */ 0)"
        return f"(/* HIP device query: {query_name}, device: {device_id} */ 0)"

    def visit_SyncNode(self, node):
        if node.sync_type == "__syncthreads":
            # HIP's __syncthreads orders global and shared memory for the block, as CUDA's does.
            self.emit_block_barrier()
        elif node.sync_type == "hipDeviceSynchronize" and self.in_device_code:
            self.refuse_device_runtime_call("runtime call hipDeviceSynchronize()")
        elif node.sync_type == "hipDeviceSynchronize":
            self.emit("// HIP device synchronize")
        elif node.sync_type == "__syncwarp" and self.is_full_warp_mask(node.args):
            # __syncwarp over the whole warp waits for every lane and orders their memory accesses, as
            # subgroupBarrier does for the subgroup.
            self.emit("subgroupBarrier();")
        elif node.sync_type == "__syncwarp":
            args = ", ".join(self.visit(arg) for arg in node.args)
            self.refuse_import(
                f"HIP __syncwarp({args}): CrossGL has no barrier over a subset of the subgroup"
            )
        else:
            self.refuse_import(f"HIP {node.sync_type}() has no CrossGL form")

    def emit_block_barrier(self):
        """Emit ``__syncthreads()``, which orders global and shared memory for the block as CUDA's does."""
        for function_name in ORDERED_WORKGROUP_BARRIER:
            self.emit(f"{function_name}();")

    def is_full_warp_mask(self, args):
        """Whether ``__syncwarp`` arguments name every lane: none, or an all-ones 32- or 64-bit literal mask."""
        if not args:
            return True
        if len(args) != 1:
            return False
        value = self.visit(args[0]).strip().rstrip("uUlL")
        try:
            return int(value, 0) in (0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF)
        except ValueError:
            return False

    def visit_CastNode(self, node):
        self.validate_record_conversion(
            node.expression, node.target_type, "explicit conversion"
        )
        referenced = referenced_type(str(node.target_type))
        if referenced is not None:
            pointee = self.convert_hip_type_to_crossgl(referenced)
            return f"(*{crossgl_cast(f'ptr<{pointee}>', f'&{self.visit(node.expression)}')})"
        target_type = self.convert_hip_type_to_crossgl(node.target_type)
        if self.is_value_compound_literal(node):
            return self.format_compound_literal(node)
        return crossgl_cast(target_type, self.visit(node.expression))

    def compound_literal_crossgl_type(self, type_name):
        return self.convert_hip_type_to_crossgl(type_name)

    def compound_literal_record(self, type_name):
        return self.record_definition_from_type(type_name)

    def compound_literal_member_type(self, record, member):
        return self.resolve_record_member_type_alias(getattr(member, "vtype", ""))

    def compound_literal_expression_record(self, expression):
        if isinstance(expression, InitializerListNode):
            return None
        return self.infer_record_expression_definition(expression)

    def convert_hip_type_to_crossgl(self, hip_type):
        """Map a HIP type name to the closest CrossGL type name."""
        if hip_type is None:
            return "void"

        if not isinstance(hip_type, str):
            hip_type = str(hip_type)

        hip_type = self.strip_type_qualifiers(hip_type)
        hip_type = self.strip_variadic_type_marker(hip_type)
        concrete_alias = self.resolve_concrete_type_alias(hip_type)
        if concrete_alias != hip_type:
            hip_type = concrete_alias
        elif "::" in hip_type:
            hip_type = self.resolve_type_alias(hip_type)
        hip_type = self.strip_elaborated_record_type_keyword(hip_type)
        hip_type = self.resolve_namespace_alias_name(hip_type)
        hip_type = self.canonical_cpp_scalar_type(hip_type)
        matrix_type = self.convert_native_matrix_helper_name_to_crossgl(hip_type)
        if matrix_type is not None:
            return matrix_type
        cooperative_group_type = self.convert_cooperative_group_type(hip_type)
        if cooperative_group_type is not None:
            return cooperative_group_type

        type_mapping = {
            # Basic types
            "void": "void",
            "bool": "bool",
            "char": "i8",
            "signed char": "i8",
            "unsigned char": "u8",
            "short": "i16",
            "signed short": "i16",
            "short int": "i16",
            "signed short int": "i16",
            "unsigned short": "u16",
            "unsigned short int": "u16",
            "int": "i32",
            "signed": "i32",
            "unsigned": "u32",
            "signed int": "i32",
            "uint": "u32",
            "unsigned int": "u32",
            "long": "i64",
            "signed long": "i64",
            "long int": "i64",
            "signed long int": "i64",
            "unsigned long": "u64",
            "unsigned long int": "u64",
            "long unsigned int": "u64",
            "long long": "i64",
            "signed long long": "i64",
            "long long int": "i64",
            "signed long long int": "i64",
            "unsigned long long": "u64",
            "unsigned long long int": "u64",
            "long long unsigned int": "u64",
            "__int64": "i64",
            "signed __int64": "i64",
            "unsigned __int64": "u64",
            "int8_t": "i8",
            "uint8_t": "u8",
            "int16_t": "i16",
            "uint16_t": "u16",
            "int32_t": "i32",
            "uint32_t": "u32",
            "int64_t": "i64",
            "uint64_t": "u64",
            "half": "f16",
            "__half": "f16",
            "__half2": "vec2<f16>",
            "__hip_bfloat16": "bfloat16",
            "hip_bfloat16": "bfloat16",
            "__hip_bfloat162": "vec2<bfloat16>",
            "hip_bfloat162": "vec2<bfloat16>",
            "float16_t": "f16",
            "float32_t": "f32",
            "float64_t": "f64",
            "rocwmma::float16_t": "f16",
            "rocwmma::float32_t": "f32",
            "rocwmma::float64_t": "f64",
            "hipComplex": "vec2<f32>",
            "hipFloatComplex": "vec2<f32>",
            "hipDoubleComplex": "vec2<f64>",
            "float": "f32",
            "double": "f64",
            "size_t": "u64",
            "ptrdiff_t": "i64",
            "intptr_t": "i64",
            "uintptr_t": "u64",
            # clock_t is long on the LP64 hosts CUDA and ROCm compile device code for (C11 7.27.1).
            "clock_t": "i64",
            "hipArray": "ptr<void>",
            "hipArray_t": "ptr<void>",
            "hipTextureObject_t": "sampler",
            "hipSurfaceObject_t": "image2D",
            # HIP vector types
            **self.VECTOR1_TYPE_MAPPING,
            **self.VECTOR_TYPE_MAPPING,
            "dim3": "vec3<u32>",
        }

        unique_ptr_type = self.convert_unique_ptr_type(hip_type)
        if unique_ptr_type is not None:
            return unique_ptr_type

        std_container_type = self.convert_std_container_type(hip_type)
        if std_container_type is not None:
            return std_container_type

        enable_if_type = self.convert_enable_if_type(hip_type)
        if enable_if_type is not None:
            return enable_if_type

        resource_type = self.convert_hip_resource_type(hip_type)
        if resource_type is not None:
            return resource_type

        if pointed_array(hip_type) is not None:
            return self.convert_hip_pointer_type(hip_type)
        if self.has_array_suffix(hip_type):
            return self.convert_hip_array_type(hip_type, type_mapping)

        _, pointer_depth = self.split_pointer_declarators(hip_type)
        if pointer_depth:
            return self.convert_hip_pointer_type(hip_type)

        if self.is_decltype_type_name(hip_type):
            return "auto"

        if hip_type in self.CROSSGL_RESERVED_IDENTIFIERS:
            # A struct named after a CrossGL keyword is declared under its renamed name.
            return self.sanitize_identifier_name(hip_type)
        if hip_type in type_mapping:
            return type_mapping[hip_type]
        # A type the program declares, or a HIP built-in type carried into the IR as a plain name; each generator
        # maps the built-ins it knows and refuses the rest (written_type_names).
        return hip_type

    # Legacy method for backwards compatibility
    def convert(self, node):
        """Legacy convert method for compatibility"""
        return self.generate(node)


def hip_to_crossgl(hip_ast) -> str:
    """Convert HIP AST to CrossGL code string"""
    converter = HipToCrossGLConverter()
    return converter.generate(hip_ast)
