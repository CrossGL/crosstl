"""Reverse code generator that emits CrossGL from Slang AST nodes."""

import re
from decimal import Decimal, InvalidOperation

from crosstl.translator.entry_names import stage_entry_attribute
from crosstl.translator.integer_literals import crossgl_legacy_octal
from crosstl.translator.renames import renamed
from crosstl.translator.stage_utils import requested_stage_name
from crosstl.translator.wide_image_types import (
    WIDE_IMAGE_FORMATS,
    wide_element_kind,
    wide_image_type,
)

from ..bit_field_members import BitFieldRun
from ..DirectX.local_template_constants import (
    write_local_constants_in_template_arguments,
)
from ..import_refusals import SlangImportRefused
from ..paired_results import store_both_results
from ..storage_image_texels import (
    IMAGE_FORMAT_ATTRIBUTES,
    crossgl_image_format,
    storage_image_element_type,
    texel_attribute_arguments,
)
from .float_literals import check_float_literal_range
from .integer_signs import SlangIntegerSigns
from .slang_bit_field_initializers import refuse_bit_field_initializer_lists
from .slang_buffer_layout_import import (
    COUNTED_BUFFER_METHODS,
    block_layout,
    has_scalar_elements,
    import_structured_buffer_layouts,
)
from .slang_classes import lower_classes, name_enum_options
from .slang_clock_import import SLANG_CLOCK_IMPORTS
from .slang_core_function_import import (
    SLANG_CORE_FUNCTION_IMPORTS,
    check_abort_arguments,
    crossgl_half_unpack_call,
    crossgl_pi_function_call,
    crossgl_ray_hit_call,
    is_double_operand,
    refuse_unwritable,
)
from .slang_defer import lower_defers
from .slang_errors import lower_errors
from .slang_generic_arguments import generic_joins, user_function_call
from .slang_hit_object_import import import_hit_objects
from .slang_image_format_inference import slang_inferred_image_format
from .slang_labeled_jumps import lower_labeled_jumps
from .slang_loose_uniforms import gather_loose_uniforms
from .slang_marked_access import lower_marked_access
from .slang_matrix_fills import SlangMatrixFillMixin
from .slang_matrix_import import SlangMatrixImportMixin
from .slang_member_types import lift_member_types
from .slang_mesh_output_types import declare_mesh_output_arrays
from .slang_narrow_arithmetic import SlangNarrowArithmeticMixin
from .slang_number_methods import convert_number_methods
from .slang_object_import import import_objects
from .slang_parameter_bindings import (
    VULKAN_SLOT_ATTRIBUTE,
    bind_parameters_in_order,
)
from .slang_pointers import (
    converted_value,
    is_pointer_type,
    pointee,
    pointer_to,
)
from .slang_rasterizer_ordered_import import (
    import_rasterizer_ordered_views,
    is_rasterizer_ordered_declaration,
)
from .slang_resource_structures import split_resource_structures
from .slang_select_import import (
    converted_select_arms,
    renamed_user_select,
    select_call_is_builtin,
    user_select_signatures,
)
from .slang_specialization_import import (
    specialization_constant_defaults,
    specialization_ids,
    specialized_workgroup_layout,
)
from .slang_spirv_assembly import lower_spirv_assembly
from .slang_stage_roles import (
    slang_geometry_primitive,
    slang_mesh_parameter_role,
    slang_mesh_stage_attributes,
    slang_patch_constant_function_names,
    slang_primitive_stage_attributes,
    slang_ray_parameter_role,
)
from .slang_stage_switch import resolve_stage_switches
from .slang_static_locals import is_static_local
from .slang_storage_image_access import (
    SlangStorageImageAccessMixin,
    texel_element_shape,
)
from .slang_subpass_inputs import subpass_input_type, subpass_load_call
from .slang_target_switch import resolve_target_switches
from .slang_texture_import import (
    clamped_sample_parts,
    crossgl_resident_call,
    load_operands,
    narrowed_texel,
    sampled_texture_type,
    status_read,
    status_texel_declarations,
    texel_subscript,
)
from .slang_type_names import sized_vector_names
from .slang_value_casts import crossgl_slang_cast_call, is_slang_marker_statement
from .slang_wave_import import crossgl_slang_wave_call
from .SlangAst import *
from .SlangLexer import *
from .SlangParser import *
from .vk_locations import placed_semantic

# Slang declares these three for its CUDA target only (``hlsl.meta.slang``), returning CUDA's ``threadIdx``,
# ``blockIdx`` and ``blockDim``. CrossGL names the same values for every target.
CUDA_THREAD_BUILTINS = {
    "cudaThreadIdx": "gl_LocalInvocationID",
    "cudaBlockIdx": "gl_WorkGroupID",
    "cudaBlockDim": "gl_WorkGroupSize",
}


class UnsupportedSlangConformanceError(ValueError):
    """Raised when Slang conformance semantics cannot be represented."""

    project_diagnostic_code = "project.translate.unsupported-feature"
    missing_capabilities = ("slang.interface-conformance-lowering",)

    def __init__(self, constructs):
        self.constructs = tuple(constructs)
        self.feature = "slang.interface-conformance"
        self.suggested_action = (
            "Remove the conformance dependency or add an explicit CrossGL "
            "interface/conformance lowering."
        )
        details = ", ".join(self.constructs)
        super().__init__(
            "Reverse Slang to CrossGL does not support interface/conformance "
            f"constructs: {details}. Suggested action: {self.suggested_action}"
        )


class SlangToCrossGLConverter(
    SlangMatrixImportMixin,
    SlangMatrixFillMixin,
    SlangStorageImageAccessMixin,
    SlangNarrowArithmeticMixin,
    SlangIntegerSigns,
):
    """Serialize Slang backend AST nodes back into CrossGL source."""

    BINARY_PRECEDENCE = {
        "||": 1,
        "&&": 2,
        "|": 3,
        "^": 4,
        "&": 5,
        "==": 6,
        "!=": 6,
        "<": 7,
        ">": 7,
        "<=": 7,
        ">=": 7,
        "<<": 8,
        ">>": 8,
        "+": 9,
        "-": 9,
        "*": 10,
        "/": 10,
        "%": 10,
    }
    ASSOCIATIVE_BINARY_OPS = {"&&", "||", "&", "|", "^"}
    DECIMAL_NUMERIC_LITERAL = re.compile(
        r"^(?P<body>(?:\d+\.\d*|\.\d+|\d+)"
        r"(?:[eE][+-]?\d+)?)(?P<suffix>[fFhHuUlL]*)$"
    )
    HEX_NUMERIC_LITERAL = re.compile(
        r"^(?P<body>0[xX][0-9a-fA-F]+)(?P<suffix>[uUlL]*)$"
    )
    HEX_FLOAT_NUMERIC_LITERAL = re.compile(
        r"^(?P<body>0[xX](?:(?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?)|"
        r"(?:\.[0-9a-fA-F]+))[pP][+-]?\d+)(?P<suffix>[fFhH]?)$"
    )
    RAY_PAYLOAD_ACCESS_SEMANTIC = re.compile(r"^(read|write)\((.*)\)$")
    ASSOCIATED_DIFFERENTIAL_TYPE = re.compile(
        r"^(?P<base>[A-Za-z_][A-Za-z0-9_]*(?:[234](?:x[234])?)?)\.Differential$"
    )
    HLSL_NAMESPACE_PREFIX = "hlsl::"
    HLSL_NAMESPACE_SPECIAL_BUILTINS = {"mad", "mul", "rcp", "saturate", "sincos"}
    HLSL_NAMESPACE_BITCAST_BUILTINS = {"asfloat", "asint", "asuint"}
    HLSL_NAMESPACE_PASSTHROUGH_BUILTINS = {
        "abs",
        "acos",
        "acosh",
        "all",
        "any",
        "asin",
        "asinh",
        "atan",
        "atanh",
        "ceil",
        "clamp",
        "cos",
        "cosh",
        "cross",
        "degrees",
        "determinant",
        "distance",
        "dot",
        "exp",
        "exp2",
        "floor",
        "fwidth",
        "isfinite",
        "isinf",
        "isnan",
        "length",
        "log",
        "log2",
        "max",
        "min",
        "normalize",
        "pow",
        "radians",
        "reflect",
        "refract",
        "round",
        "sign",
        "sin",
        "sinh",
        "smoothstep",
        "sqrt",
        "step",
        "tan",
        "tanh",
        "transpose",
        "trunc",
    }
    # Cube texture types, whose sample methods take no texel offset.
    CUBE_TEXTURE_RESOURCE_BASES = frozenset(
        {
            "TextureCube",
            "TextureCubeArray",
            "SamplerCube",
            "SamplerCubeArray",
            "SamplerCubeShadow",
            "SamplerCubeArrayShadow",
        }
    )

    SAMPLE_METHOD_MAP = {
        "Sample": "texture",
        "SampleBias": "texture",
        "SampleCmp": "textureCompare",
        "SampleCmpBias": "textureCompare",
        "SampleCmpLevel": "textureCompareLod",
        "SampleCmpLevelZero": "textureCompareLod",
        "SampleCmpGrad": "textureCompareGrad",
        "SampleLevel": "textureLod",
        "SampleLOD": "textureLod",
        "SampleGrad": "textureGrad",
        "Load": "texelFetch",
    }
    GATHER_METHOD_COMPONENTS = {
        "Gather": None,
        "GatherRed": "0",
        "GatherGreen": "1",
        "GatherBlue": "2",
        "GatherAlpha": "3",
    }
    GATHER_COMPARE_METHODS = {"GatherCmp", "GatherCmpRed"}
    LOD_QUERY_METHOD_COMPONENTS = {
        "CalculateLevelOfDetail": "x",
        "CalculateLevelOfDetailUnclamped": "y",
    }
    SAMPLEABLE_RESOURCE_TYPES = {
        "Buffer",
        "Texture1D",
        "Texture1DArray",
        "Texture2D",
        "Texture2DArray",
        "Texture2DMS",
        "Texture2DMSArray",
        "Texture3D",
        "TextureCube",
        "TextureCubeArray",
        "Sampler1D",
        "Sampler1DArray",
        "Sampler2D",
        "Sampler2DArray",
        "Sampler2DMS",
        "Sampler2DMSArray",
        "Sampler3D",
        "SamplerCube",
        "SamplerCubeArray",
        "Sampler2DShadow",
        "Sampler2DArrayShadow",
        "SamplerCubeShadow",
        "SamplerCubeArrayShadow",
    }
    STORAGE_IMAGE_RESOURCE_TYPES = {
        "RWBuffer",
        "RWTexture1D",
        "RWTexture1DArray",
        "RWTexture2D",
        "RWTexture2DArray",
        "RWTexture2DMS",
        "RWTexture2DMSArray",
        "RWTexture3D",
        "RWTextureCube",
        "RWTextureCubeArray",
    }
    BUFFER_RESOURCE_TYPES = {
        "StructuredBuffer",
        "RWStructuredBuffer",
        "ByteAddressBuffer",
        "RWByteAddressBuffer",
    }
    BYTE_ADDRESS_BUFFER_RESOURCE_TYPES = {
        "ByteAddressBuffer",
        "RWByteAddressBuffer",
    }
    CROSSGL_BUILTIN_TYPE_NAMES = {
        "void",
        "bool",
        "i8",
        "i16",
        "i32",
        "i64",
        "u8",
        "u16",
        "u32",
        "u64",
        "f16",
        "f32",
        "f64",
        "int",
        "uint",
        "float",
        "double",
        "half",
        "char",
        "string",
        "vec2",
        "vec3",
        "vec4",
        "ivec2",
        "ivec3",
        "ivec4",
        "uvec2",
        "uvec3",
        "uvec4",
        "bvec2",
        "bvec3",
        "bvec4",
        "mat2",
        "mat3",
        "mat4",
        "mat2x2",
        "mat2x3",
        "mat2x4",
        "mat3x2",
        "mat3x3",
        "mat3x4",
        "mat4x2",
        "mat4x3",
        "mat4x4",
        "dvec2",
        "dvec3",
        "dvec4",
        "dmat2",
        "dmat3",
        "dmat4",
        "dmat2x2",
        "dmat2x3",
        "dmat2x4",
        "dmat3x2",
        "dmat3x3",
        "dmat3x4",
        "dmat4x2",
        "dmat4x3",
        "dmat4x4",
        "sampler",
        "image1D",
        "image1DArray",
        "image2D",
        "image2DArray",
        "image2DMS",
        "image2DMSArray",
        "image3D",
        "imageCube",
        "imageCubeArray",
        "iimage1D",
        "iimage1DArray",
        "iimage2D",
        "iimage2DArray",
        "iimage2DMS",
        "iimage2DMSArray",
        "iimage3D",
        "iimageCube",
        "iimageCubeArray",
        "uimage1D",
        "uimage1DArray",
        "uimage2D",
        "uimage2DArray",
        "uimage2DMS",
        "uimage2DMSArray",
        "uimage3D",
        "uimageCube",
        "uimageCubeArray",
    }
    BYTE_ADDRESS_BUFFER_METHOD_MAP = {
        "Load": "buffer_load",
        "Load2": "buffer_load2",
        "Load3": "buffer_load3",
        "Load4": "buffer_load4",
        "Store": "buffer_store",
        "Store2": "buffer_store2",
        "Store3": "buffer_store3",
        "Store4": "buffer_store4",
    }
    GET_DIMENSIONS_TEXTURE_DIMENSIONS = {
        "Buffer": 1,
        "Texture1D": 1,
        "Texture1DArray": 2,
        "Texture2D": 2,
        "Texture2DArray": 3,
        "Texture3D": 3,
        "TextureCube": 2,
        "TextureCubeArray": 3,
        "Sampler1D": 1,
        "Sampler1DArray": 2,
        "Sampler2D": 2,
        "Sampler2DArray": 3,
        "Sampler3D": 3,
        "SamplerCube": 2,
        "SamplerCubeArray": 3,
        "Sampler2DShadow": 2,
        "Sampler2DArrayShadow": 3,
        "SamplerCubeShadow": 2,
        "SamplerCubeArrayShadow": 3,
    }
    GET_DIMENSIONS_IMAGE_DIMENSIONS = {
        "RWBuffer": 1,
        "RWTexture1D": 1,
        "RWTexture1DArray": 2,
        "RWTexture2D": 2,
        "RWTexture2DArray": 3,
        "RWTexture3D": 3,
        "RWTextureCube": 2,
        "RWTextureCubeArray": 3,
    }
    GET_DIMENSIONS_MULTISAMPLE_DIMENSIONS = {
        "Texture2DMS": 2,
        "Texture2DMSArray": 3,
        "Sampler2DMS": 2,
        "Sampler2DMSArray": 3,
        "RWTexture2DMS": 2,
        "RWTexture2DMSArray": 3,
    }
    CROSSGL_RESERVED_IDENTIFIERS = {
        "as",
        "async",
        "await",
        "bool",
        "box",
        "break",
        "buffer",
        "cbuffer",
        "char",
        "class",
        "compute",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "elif",
        "enum",
        "extern",
        "false",
        "float",
        "for",
        "fragment",
        "from",
        "fn",
        "geometry",
        "global",
        "half",
        "if",
        "image1D",
        "image1DArray",
        "image2D",
        "image2DArray",
        "image2DMS",
        "image2DMSArray",
        "image3D",
        "imageCube",
        "imageCubeArray",
        "impl",
        "import",
        "in",
        "int",
        "interface",
        "kernel",
        "layout",
        "let",
        "local",
        "loop",
        "match",
        "mesh",
        "module",
        "move",
        "mut",
        "namespace",
        "private",
        "protected",
        "pub",
        "ref",
        "return",
        "safe",
        "sampler",
        "sampler1D",
        "sampler1DArray",
        "sampler2DArray",
        "sampler2DMS",
        "sampler2DMSArray",
        "sampler2DShadow",
        "sampler2DArrayShadow",
        "sampler3D",
        "samplerCube",
        "samplerCubeArray",
        "samplerCubeShadow",
        "samplerCubeArrayShadow",
        "shader",
        "shared",
        "static",
        "string",
        "struct",
        "switch",
        "task",
        "tessellation",
        "trait",
        "true",
        "uint",
        "uniform",
        "unsafe",
        "use",
        "var",
        "vertex",
        "void",
        "while",
        "workgroup",
        "yield",
    }

    def __init__(self, zero_base_vertex=False):
        """Create a converter.

        ``zero_base_vertex`` declares that every draw the shader runs in has a zero base vertex. ``SV_VertexID``
        excludes the base vertex, which the vertex index of OpenGL, Vulkan and Metal includes, so by default it
        imports as ``gl_RelativeVertexID`` (see ``crosstl.translator.semantics.relative_vertex_ids``); under the
        declaration it imports as ``gl_VertexID``.
        """
        self.vertex_inputs = []
        self.vertex_outputs = []
        self.fragment_inputs = []
        self.fragment_outputs = []
        self.cbuffers = []
        self.type_map = {
            "void": "void",
            "float2": "vec2",
            "float3": "vec3",
            "float4": "vec4",
            "float2x2": "mat2",
            "float3x3": "mat3",
            "float4x4": "mat4",
            "int": "int",
            "int2": "ivec2",
            "int3": "ivec3",
            "int4": "ivec4",
            "uint": "uint",
            "uint2": "uvec2",
            "uint3": "uvec3",
            "uint4": "uvec4",
            # Packed 8-bit vectors are plain 32-bit words in CrossGL, matching
            # the HLSL importer and the uint results of pack_s8/pack_u8.
            "int8_t4_packed": "uint",
            "uint8_t4_packed": "uint",
            "bool": "bool",
            "bool2": "bvec2",
            "bool3": "bvec3",
            "bool4": "bvec4",
            "float": "float",
            "double": "double",
            # Slang's Texture* types are images without a sampler, as HLSL's are: slangc declares an
            # OpTypeImage for each and combines it with a SamplerState only where a call samples it.
            # A typed buffer view is GLSL's texel buffer.
            "Buffer": "samplerBuffer",
            "Texture1D": "texture1D",
            "Texture1DArray": "texture1DArray",
            "Texture2D": "texture2D",
            "Texture2DArray": "texture2DArray",
            "Texture2DMS": "texture2DMS",
            "Texture2DMSArray": "texture2DMSArray",
            "Texture3D": "texture3D",
            "TextureCube": "textureCube",
            "TextureCubeArray": "textureCubeArray",
            "SamplerState": "sampler",
            "SamplerComparisonState": "sampler",
            "Sampler1D": "sampler1D",
            "Sampler1DArray": "sampler1DArray",
            "Sampler2D": "sampler2D",
            "Sampler2DArray": "sampler2DArray",
            "Sampler2DMS": "sampler2DMS",
            "Sampler2DMSArray": "sampler2DMSArray",
            "Sampler3D": "sampler3D",
            "SamplerCube": "samplerCube",
            "SamplerCubeArray": "samplerCubeArray",
            "Sampler2DShadow": "sampler2DShadow",
            "Sampler2DArrayShadow": "sampler2DArrayShadow",
            "SamplerCubeShadow": "samplerCubeShadow",
            "SamplerCubeArrayShadow": "samplerCubeArrayShadow",
            "RWBuffer": "imageBuffer",
            "RWTexture1D": "image1D",
            "RWTexture1DArray": "image1DArray",
            "RWTexture2D": "image2D",
            "RWTexture2DArray": "image2DArray",
            "RWTexture2DMS": "image2DMS",
            "RWTexture2DMSArray": "image2DMSArray",
            "RWTexture3D": "image3D",
            "RWTextureCube": "imageCube",
            "RWTextureCubeArray": "imageCubeArray",
            "RaytracingAccelerationStructure": "accelerationStructureEXT",
        }
        self.function_map = {
            "countbits": "bitCount",
            "ddx": "dFdx",
            "ddx_coarse": "dFdxCoarse",
            "ddx_fine": "dFdxFine",
            "ddy": "dFdy",
            "ddy_coarse": "dFdyCoarse",
            "ddy_fine": "dFdyFine",
            "firstbithigh": "findMSB",
            "firstbitlow": "findLSB",
            "fwidth_coarse": "fwidthCoarse",
            "fwidth_fine": "fwidthFine",
            "frac": "fract",
            "fmod": "fmod",
            "lerp": "mix",
            # Slang's ReorderThread is HLSL's dx::MaybeReorderThread; both take (hint, bits).
            "ReorderThread": "dx::MaybeReorderThread",
            "MaybeReorderThread": "dx::MaybeReorderThread",
            "reversebits": "bitfieldReverse",
            "rsqrt": "inversesqrt",
            "atan2": "atan",
            # HLSL barrier intrinsics, mapped the same way as the HLSL importer.
            "GroupMemoryBarrierWithGroupSync": "workgroupBarrier",
            # GroupMemoryBarrier orders groupshared memory only: GLSL's memoryBarrierShared, not groupMemoryBarrier,
            # which orders buffer and image accesses as well.
            "GroupMemoryBarrier": "memoryBarrierShared",
            "DeviceMemoryBarrier": "deviceMemoryBarrier",
            "AllMemoryBarrier": "allMemoryBarrier",
        }
        # A barrier with group sync that orders device memory releases the writes before it and acquires them
        # after it: a fence on each side of the execution barrier. DeviceMemoryBarrierWithGroupSync does not order
        # groupshared memory, so its execution barrier is workgroupExecutionBarrier.
        self.function_statement_sequences = {
            "DeviceMemoryBarrierWithGroupSync": (
                "deviceMemoryBarrier",
                "workgroupExecutionBarrier",
                "deviceMemoryBarrier",
            ),
            "AllMemoryBarrierWithGroupSync": (
                "allMemoryBarrier",
                "workgroupBarrier",
                "allMemoryBarrier",
            ),
        }
        self.user_function_names = set()
        self.user_select_signatures = set()
        self.patch_constant_function_names = frozenset()
        self.narrow_function_returns = {}
        self.function_return_types = {}
        self.generic_joins = {}
        self.reset_matrix_fills(())
        self.function_name_map = {}
        self.sampleable_resource_scopes = [set()]
        self.sampleable_resource_type_scopes = [{}]
        self.storage_image_resource_scopes = [set()]
        self.storage_image_resource_type_scopes = [{}]
        self.variable_type_scopes = [{}]
        self.struct_member_types = {}
        self.identifier_rename_scopes = [{}]
        self.identifier_used_name_scopes = [set()]
        self.struct_member_name_maps = {}
        self.generated_temp_index = 0
        self.vertex_input_structs = set()

        self.semantic_map = {
            # Classic vertex semantics, as the HLSL importer maps them: index 0
            # is the CrossGL name that takes the semantic's fixed location
            # (stage_io_semantic_locations), and an HLSL semantic without an
            # index is index 0.
            "POSITION": "Position",
            "POSITION0": "Position",
            "POSITION1": "in_Position1",
            "POSITION2": "in_Position2",
            "POSITION3": "in_Position3",
            "POSITION4": "in_Position4",
            "POSITION5": "in_Position5",
            "POSITION6": "in_Position6",
            "POSITION7": "in_Position7",
            "NORMAL": "Normal",
            "NORMAL0": "Normal",
            "NORMAL1": "in_Normal1",
            "NORMAL2": "in_Normal2",
            "NORMAL3": "in_Normal3",
            "NORMAL4": "in_Normal4",
            "NORMAL5": "in_Normal5",
            "NORMAL6": "in_Normal6",
            "NORMAL7": "in_Normal7",
            "TANGENT": "Tangent",
            "TANGENT0": "Tangent",
            "TANGENT1": "in_Tangent1",
            "TANGENT2": "in_Tangent2",
            "TANGENT3": "in_Tangent3",
            "TANGENT4": "in_Tangent4",
            "TANGENT5": "in_Tangent5",
            "TANGENT6": "in_Tangent6",
            "TANGENT7": "in_Tangent7",
            "BINORMAL": "Binormal",
            "BINORMAL0": "Binormal",
            "BINORMAL1": "in_Binormal1",
            "BINORMAL2": "in_Binormal2",
            "BINORMAL3": "in_Binormal3",
            "BINORMAL4": "in_Binormal4",
            "BINORMAL5": "in_Binormal5",
            "BINORMAL6": "in_Binormal6",
            "BINORMAL7": "in_Binormal7",
            # Vertex inputs color
            "COLOR": "Color",
            "COLOR0": "Color0",
            "COLOR1": "Color1",
            "COLOR2": "Color2",
            "COLOR3": "Color3",
            "COLOR4": "Color4",
            "COLOR5": "Color5",
            "COLOR6": "Color6",
            "COLOR7": "Color7",
            # Vertex inputs texcoord
            "TEXCOORD": "TexCoord",
            "TEXCOORD0": "TexCoord0",
            "TEXCOORD1": "TexCoord1",
            "TEXCOORD2": "TexCoord2",
            "TEXCOORD3": "TexCoord3",
            "TEXCOORD4": "TexCoord4",
            "TEXCOORD5": "TexCoord5",
            "TEXCOORD6": "TexCoord6",
            "TEXCOORD7": "TexCoord7",
            # Vertex inputs instance
            "FRONT_FACE": "gl_IsFrontFace",
            "PRIMITIVE_ID": "gl_PrimitiveID",
            "INSTANCE_ID": "gl_InstanceID",
            # SV_VertexID excludes the draw's base vertex, which gl_VertexID
            # includes; see crosstl.translator.semantics.relative_vertex_ids.
            "VERTEX_ID": "gl_RelativeVertexID",
            "SV_VertexID": "gl_RelativeVertexID",
            "SV_InstanceID": "gl_InstanceID",
            # Draw parameters; slangc lowers them to SPIR-V's BuiltIn
            # BaseVertex, BaseInstance and DrawIndex.
            "SV_VulkanVertexID": "gl_VertexIndex",
            "SV_VulkanInstanceID": "gl_InstanceIndex",
            "SV_StartVertexLocation": "gl_BaseVertex",
            "SV_StartInstanceLocation": "gl_BaseInstance",
            "SV_DrawIndex": "gl_DrawID",
            "SV_PrimitiveID": "gl_PrimitiveID",
            # Geometry and tessellation values, as the HLSL importer maps them.
            "SV_GSInstanceID": "gl_InvocationID",
            "SV_OutputControlPointID": "gl_InvocationID",
            "SV_TessFactor": "gl_TessLevelOuter",
            "SV_InsideTessFactor": "gl_TessLevelInner",
            "SV_DomainLocation": "gl_TessCoord",
            "SV_CullPrimitive": "gl_CullPrimitiveEXT",
            # Vertex outputs. The clip position is the built-in, as the HLSL
            # importer maps it; a fragment input is gl_FragCoord (map_semantic).
            "SV_Position": "gl_Position",
            "SV_Position0": "gl_Position",
            "SV_Position1": "Out_Position1",
            "SV_Position2": "Out_Position2",
            "SV_Position3": "Out_Position3",
            "SV_Position4": "Out_Position4",
            "SV_Position5": "Out_Position5",
            "SV_Position6": "Out_Position6",
            "SV_Position7": "Out_Position7",
            # Fragment inputs
            "SV_IsFrontFace": "gl_FrontFacing",
            "SV_PointCoord": "gl_PointCoord",
            "SV_SampleIndex": "gl_SampleID",
            "SV_Barycentrics": "gl_BaryCoordEXT",
            # Fragment outputs take the CrossGL spellings the HLSL import gives them: SV_Target is gl_FragColor,
            # SV_Target<N> is gl_FragData[N] (map_semantic) and SV_Depth is gl_FragDepth.
            "SV_Target": "gl_FragColor",
            "SV_Depth": "gl_FragDepth",
            # SV_Coverage is also a fragment input, handled contextually
            # for parameters in map_semantic.
            "SV_Coverage": "gl_SampleMask",
            "SV_ViewID": "gl_ViewIndex",
            "SV_RenderTargetArrayIndex": "gl_Layer",
            "SV_ViewportArrayIndex": "gl_ViewportIndex",
            "SV_ClipDistance": "gl_ClipDistance",
            "SV_PointSize": "gl_PointSize",
            "SV_CullDistance": "gl_CullDistance",
            # Compute shader
            "SV_GroupID": "gl_WorkGroupID",
            "SV_GroupThreadID": "gl_LocalInvocationID",
            "SV_DispatchThreadID": "gl_GlobalInvocationID",
            "SV_GroupIndex": "gl_LocalInvocationIndex",
        }
        if zero_base_vertex:
            for semantic in ("VERTEX_ID", "SV_VertexID"):
                self.semantic_map[semantic] = "gl_VertexID"
        self.hlsl_system_semantic_map = {
            semantic.lower(): mapped
            for semantic, mapped in self.semantic_map.items()
            if semantic.lower().startswith("sv_")
        }
        self.interpolation_qualifiers = {
            "centroid",
            "flat",
            "linear",
            "linear_centroid",
            "linear_noperspective",
            "linear_noperspective_centroid",
            "linear_sample",
            "nointerpolation",
            "noperspective",
            "pervertex",
            "sample",
            "smooth",
        }

    # The target the program is translated to, which selects the arms of ``__target_switch``.
    target = None
    imports_glsl_module = False

    def generate(self, ast):
        resolve_target_switches(ast, self.target)
        resolve_stage_switches(ast)
        declare_mesh_output_arrays(ast)
        lower_spirv_assembly(ast)
        lower_marked_access(ast)
        lower_classes(ast)
        name_enum_options(ast)
        lower_errors(ast)
        # slangc gives a block without members no binding.
        ast.cbuffers[:] = [block for block in ast.cbuffers if block.members]
        lift_member_types(ast)
        convert_number_methods(ast)
        import_hit_objects(ast)
        write_local_constants_in_template_arguments(ast)
        split_resource_structures(ast)
        gather_loose_uniforms(ast, self.has_explicit_stage_attribute)
        import_objects(ast, self.target)
        self.raise_for_unsupported_conformance_constructs(ast)
        refuse_bit_field_initializer_lists(ast)
        bind_parameters_in_order(ast)
        exported_functions = [
            exp.item
            for exp in getattr(ast, "exports", [])
            if isinstance(getattr(exp, "item", None), FunctionNode)
        ]
        extension_methods = self.collect_lowerable_extension_methods(ast)
        functions = [
            *getattr(ast, "functions", []),
            *extension_methods,
            *exported_functions,
        ]
        bodies = [
            *functions,
            *(
                method
                for struct in ast.structs
                for method in getattr(struct, "methods", None) or []
            ),
        ]
        lower_defers(bodies)
        lower_labeled_jumps(bodies)
        import_rasterizer_ordered_views(ast, functions)
        layout_problems = import_structured_buffer_layouts(ast, functions)
        if layout_problems:
            raise SlangImportRefused(layout_problems)
        self.module_has_explicit_stage_entries = any(
            self.has_explicit_stage_attribute(func) for func in functions
        )
        local_structs = self.collect_function_local_structs(functions)
        exported_structs = [
            exp.item
            for exp in getattr(ast, "exports", [])
            if isinstance(getattr(exp, "item", None), StructNode)
        ]
        self.vertex_input_structs = self.collect_vertex_input_structs(
            functions, [*ast.structs, *local_structs, *exported_structs]
        )
        self.user_function_names = {getattr(func, "name", None) for func in functions}
        self.user_function_names.discard(None)
        self.patch_constant_function_names = slang_patch_constant_function_names(
            functions
        )
        self.collect_narrow_function_returns(functions)
        self.function_return_types = {
            function.name: function.return_type for function in functions
        }
        self.generic_joins = generic_joins(functions)
        self.reset_matrix_fills(functions, ast.structs)
        self.function_name_map = self.collect_function_name_map(functions)
        self.user_select_signatures = user_select_signatures(functions)
        if self.user_select_signatures:
            # A CrossGL ``select`` is the built-in, so the source's own ``select`` takes a name of its own.
            self.function_name_map["select"] = renamed_user_select(
                ast, self.function_name_map.values()
            )
        self.struct_name_map = self.collect_struct_name_map(
            [*ast.structs, *local_structs, *exported_structs]
        )
        resource_types = self.collect_sampleable_resource_types(ast)
        storage_image_types = self.collect_storage_image_resource_types(ast)
        self.struct_member_types = self.collect_struct_member_types(ast, local_structs)
        self.struct_member_name_maps = self.collect_struct_member_name_maps(
            ast, local_structs
        )
        self.identifier_rename_scopes = [{}]
        self.identifier_used_name_scopes = [set()]
        self.generated_temp_index = 0
        self.register_global_identifier_renames(ast)
        self.variable_type_scopes = [self.collect_global_variable_types(ast)]
        self.enumerator_names = {
            enum.name: {member_name for member_name, _ in enum.members}
            for enum in getattr(ast, "enums", []) or []
            if isinstance(enum, EnumNode)
        }
        self.specialization_constant_ids = specialization_ids(
            ast.global_vars,
            exported=[
                exp.item
                for exp in getattr(ast, "exports", [])
                if isinstance(
                    getattr(exp, "item", None), (VariableNode, AssignmentNode)
                )
            ],
        )
        self.specialization_constant_defaults = specialization_constant_defaults(
            ast.global_vars,
            self.specialization_constant_ids,
            exported=[
                exp.item
                for exp in getattr(ast, "exports", [])
                if isinstance(getattr(exp, "item", None), AssignmentNode)
            ],
        )
        self.specialization_dependent_names = set()
        self.source_type_aliases = {
            alias.new_type: alias.original_type
            for alias in getattr(ast, "typedefs", []) or []
            if getattr(alias, "new_type", None)
            and getattr(alias, "original_type", None)
        }
        self.program_generic_type_names = self.collect_generic_type_parameter_names(ast)
        self.reset_matrix_import_state(
            ast, [*ast.structs, *local_structs, *exported_structs]
        )
        self.sampleable_resource_scopes = [set(resource_types)]
        self.sampleable_resource_type_scopes = [resource_types]
        self.storage_image_resource_scopes = [set(storage_image_types)]
        self.storage_image_resource_type_scopes = [storage_image_types]
        self.imports_glsl_module = any(
            str(item.module_name) == "glsl" for item in ast.imports or []
        )
        code = ""
        if ast.imports:
            for imp in ast.imports:
                code += f"import {self.format_import_path(imp.module_name)};\n"
            code += "\n"
        if getattr(ast, "includes", None):
            for include in ast.includes:
                code += f"import {self.format_import_path(include)};\n"
            code += "\n"
        code += "shader main {\n"
        if ast.exports:
            for exp in ast.exports:
                code += self.generate_export(exp)
            code += "\n"
        for node in ast.typedefs:
            code += f"    {self.generate_typedef(node)}\n"
        for enum in getattr(ast, "enums", []) or []:
            if isinstance(enum, EnumNode):
                code += f"    enum {enum.name} {{\n"
                for member_name, member_value in enum.members:
                    if member_value is None:
                        code += f"        {member_name},\n"
                    else:
                        value = self.generate_expression(member_value)
                        code += f"        {member_name} = {value},\n"
                code += "    }\n"
        for node in [*ast.structs, *local_structs]:
            if self.is_forward_struct_declaration(node):
                continue
            if getattr(node, "is_block_declaration", False):
                # Written in its block by generate_function_body.
                continue
            if isinstance(node, StructNode):
                self.refuse_struct_subscripts(node)
                code += f"    struct {self.format_struct_declaration_name(node)} {{\n"
                code += self.generate_struct_members(node, 2)
                code += self.generate_struct_methods(node)
                code += "    }\n"
        for node in ast.global_vars:
            code += self.generate_global_variable(node)
        if ast.cbuffers:
            code += "    // Constant Buffers\n"
            code += self.generate_cbuffers(ast)

        for func in [*ast.functions, *extension_methods]:
            if getattr(func, "is_declaration", False):
                # A prototype (``float f(float x);``) declares nothing CrossGL needs: CrossGL functions may be
                # called before their definition, and each generator writes the prototypes its target wants.
                continue
            qualifier = self.effective_function_qualifier(func)
            if qualifier == "vertex":
                code += "    vertex {\n"
                code += self.generate_function(func)
                code += "    }\n\n"
            elif qualifier == "fragment":
                code += "    fragment {\n"
                if any(
                    str(attribute.get("name", "")).lower() == "earlydepthstencil"
                    for attribute in getattr(func, "attributes", None) or []
                ):
                    # [earlydepthstencil] is CrossGL's early_fragment_tests stage layout.
                    code += "        layout(early_fragment_tests) in;\n"
                if any(
                    str(attribute.get("name", "")).lower() == "postdepthcoverage"
                    for attribute in getattr(func, "attributes", None) or []
                ):
                    code += "        layout(post_depth_coverage) in;\n"
                code += self.generate_function(func)
                code += "    }\n\n"

            elif qualifier == "compute":
                code += "    compute {\n"
                code += self.generate_numthreads_layout(func)
                code += self.generate_function(func)
                code += "    }\n\n"
            elif qualifier:
                code += f"    {qualifier} {{\n"
                code += slang_mesh_stage_attributes(func, qualifier)
                code += slang_primitive_stage_attributes(func, qualifier)
                code += self.generate_function(func)
                code += "    }\n\n"
            else:
                code += self.generate_function(func)

        code += "}\n"
        setters = self.generate_matrix_row_setters()
        if setters:
            head = "shader main {\n"
            start = code.index(head) + len(head)
            code = code[:start] + setters + code[start:]
        return code

    def generate_typedef(self, node):
        # CrossGL reads only the C spelling as an alias; ``typealias A = B;``
        # would declare nothing and leave every use of ``A`` undeclared (#3309).
        original_type = self.map_type(node.original_type)
        return f"typedef {original_type} {node.new_type};"

    def raise_for_unsupported_conformance_constructs(self, ast):
        constructs = []

        for struct in getattr(ast, "structs", []) or []:
            constructs.extend(
                self.format_typedef_generic_constraints(getattr(struct, "typedefs", []))
            )

        for extension in getattr(ast, "extensions", []) or []:
            conformances = getattr(extension, "conformances", []) or []
            if not self.is_lowerable_extension(extension):
                suffix = f" : {', '.join(conformances)}" if conformances else ""
                constructs.append(f"extension {extension.extended_type}{suffix}")
            constructs.extend(
                self.format_typedef_generic_constraints(
                    getattr(extension, "typedefs", [])
                )
            )
            for method in getattr(extension, "methods", []) or []:
                constructs.extend(self.format_function_generic_constraints(method))

        for function in getattr(ast, "functions", []) or []:
            constructs.extend(self.format_function_generic_constraints(function))

        constructs.extend(
            self.format_typedef_generic_constraints(getattr(ast, "typedefs", []))
        )

        for export in getattr(ast, "exports", []) or []:
            item = getattr(export, "item", None)
            if isinstance(item, ExtensionNode):
                conformances = getattr(item, "conformances", []) or []
                suffix = f" : {', '.join(conformances)}" if conformances else ""
                constructs.append(f"extension {item.extended_type}{suffix}")
            elif isinstance(item, FunctionNode):
                constructs.extend(self.format_function_generic_constraints(item))

        if constructs:
            raise UnsupportedSlangConformanceError(constructs)

    def format_typedef_generic_constraints(self, typedefs):
        constraints = []
        for typedef in typedefs or []:
            for constraint in getattr(typedef, "generic_constraints", []) or []:
                if self.is_erased_generic_constraint(constraint):
                    continue
                relation = getattr(constraint, "relation", ":")
                constraints.append(
                    f"typealias {typedef.new_type} where "
                    f"{constraint.parameter} {relation} {constraint.constraint_type}"
                )
        return constraints

    def format_function_generic_constraints(self, function):
        constraints = []
        for constraint in getattr(function, "generic_constraints", []) or []:
            if self.is_erased_generic_constraint(constraint):
                continue
            relation = getattr(constraint, "relation", ":")
            constraints.append(
                f"function {function.name} where "
                f"{constraint.parameter} {relation} {constraint.constraint_type}"
            )
        return constraints

    def collect_lowerable_extension_methods(self, ast):
        methods = []
        for extension in getattr(ast, "extensions", []) or []:
            if not self.is_lowerable_extension(extension):
                continue
            for method in getattr(extension, "methods", []) or []:
                if getattr(method, "is_declaration", False):
                    continue
                if getattr(method, "generic_constraints", None):
                    continue
                methods.append(method)
        return methods

    def is_lowerable_extension(self, extension):
        return not (
            getattr(extension, "conformances", None)
            or getattr(extension, "typedefs", None)
            or getattr(extension, "generic_parameters", None)
            or getattr(extension, "generic_constraints", None)
        )

    def is_erased_generic_constraint(self, constraint):
        relation = getattr(constraint, "relation", ":")
        parameter = getattr(constraint, "parameter", "")
        constraint_type = getattr(constraint, "constraint_type", "")
        if relation == ":" and constraint_type.startswith("__Builtin"):
            return True
        if relation == "==" and parameter == f"{constraint_type}.Differential":
            return True
        return relation == "==" and self.is_plain_generic_type_parameter(parameter)

    def is_plain_generic_type_parameter(self, parameter):
        return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(parameter)))

    def is_forward_struct_declaration(self, node):
        return isinstance(node, StructNode) and getattr(
            node, "is_forward_declaration", False
        )

    def effective_function_qualifier(self, func):
        # ``qualifier`` holds the stage a ``[shader("...")]`` attribute names; one that names no stage is refused.
        qualifier = getattr(func, "qualifier", None)
        qualifier = requested_stage_name(qualifier) if qualifier else None
        if qualifier:
            return qualifier
        if getattr(func, "numthreads", None):
            return "compute"
        if getattr(self, "module_has_explicit_stage_entries", False):
            return None
        return self.stage_from_result_semantic(func) or qualifier

    @staticmethod
    def has_explicit_stage_attribute(func):
        return bool(
            getattr(func, "qualifier", None) or getattr(func, "numthreads", None)
        )

    @staticmethod
    def stage_from_result_semantic(func):
        """Return the stage that a result semantic implies for an entry point without ``[shader(...)]``.

        Without the attribute the compiler's ``-stage`` option chooses the stage. A result bound to ``SV_Target``
        is a fragment output and one bound to ``SV_Position`` a vertex output, as the HLSL import infers them.
        """
        semantic = str(getattr(func, "semantic", None) or "").strip().upper()
        if semantic.startswith("SV_TARGET"):
            return "fragment"
        if semantic == "SV_POSITION":
            return "vertex"
        return None

    @staticmethod
    def is_position_semantic(semantic):
        return re.fullmatch(r"SV_POSITION\d*", str(semantic or "").upper()) is not None

    def collect_vertex_input_structs(self, functions, structs):
        """Return the structs that entry points use only as vertex inputs.

        A vertex input reads ``SV_Position`` as an ordinary attribute and every other stage interface as the
        position built-in (DXC's signature interpretation table), so a member of these structs stays an attribute.
        A CrossGL struct member or parameter carries one semantic, so an ``SV_Position`` that is both a vertex
        input and a stage output is refused.
        """
        vertex_inputs = set()
        other_uses = set()
        reasons = []
        for func in functions:
            stage = self.effective_function_qualifier(func)
            if not stage:
                continue
            other_uses.add(str(func.return_type))
            for param in getattr(func, "params", []) or []:
                qualifiers = {
                    str(qualifier).lower()
                    for qualifier in getattr(param, "qualifiers", []) or []
                }
                if stage == "vertex" and "out" not in qualifiers:
                    vertex_inputs.add(str(param.vtype))
                if stage != "vertex" or qualifiers.intersection({"out", "inout"}):
                    other_uses.add(str(param.vtype))
                if (
                    stage == "vertex"
                    and "inout" in qualifiers
                    and self.is_position_semantic(param.semantic)
                ):
                    reasons.append(
                        f"inout vertex parameter {param.name} : {param.semantic} is an "
                        "attribute as input and the position built-in as output"
                    )
        for struct in structs:
            name = getattr(struct, "name", None)
            if name not in vertex_inputs or name not in other_uses:
                continue
            for member in getattr(struct, "members", []) or []:
                if self.is_position_semantic(getattr(member, "semantic", None)):
                    reasons.append(
                        f"{name}.{member.name} : {member.semantic} is an attribute in "
                        f"the vertex input {name} and the position built-in where "
                        f"{name} is a stage output"
                    )
        if reasons:
            raise SlangImportRefused(reasons)
        return vertex_inputs - other_uses

    def format_import_path(self, path):
        path = str(path)
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", path):
            return path
        escaped = path.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

    def collect_function_name_map(self, functions):
        name_map = {}
        used_names = set()
        for function in functions:
            name = getattr(function, "name", None)
            if not name or name in name_map:
                continue
            safe_name = self.sanitize_crossgl_identifier(name, used_names)
            name_map[name] = safe_name
            used_names.add(safe_name)
        return name_map

    def collect_struct_name_map(self, structs):
        """The CrossGL name of each struct whose Slang name is a CrossGL keyword, such as ``match``.

        A renamed struct takes a name that no other struct or function of the program has.
        """
        names = {getattr(struct, "name", None) for struct in structs}
        names.discard(None)
        used_names = {str(name) for name in names}
        used_names.update(self.function_name_map.values())
        name_map = {}
        for name in sorted(names, key=str):
            if not self.crossgl_identifier_needs_sanitizing(name):
                continue
            safe_name = self.sanitize_crossgl_identifier(name, used_names)
            name_map[str(name)] = safe_name
            used_names.add(safe_name)
        return name_map

    def rename_struct_types(self, type_name):
        """``type_name`` with each struct name of ``struct_name_map`` in it written as its CrossGL name."""
        name_map = getattr(self, "struct_name_map", None)
        if not name_map or not isinstance(type_name, str):
            return type_name
        # Only the renamed struct names match, longest first, so each match has a CrossGL name.
        names = "|".join(
            re.escape(name) for name in sorted(name_map, key=lambda n: (-len(n), n))
        )
        return re.sub(
            rf"(?<![\w.:])(?:{names})(?![\w(])",
            lambda match: name_map[match.group(0)],
            type_name,
        )

    def format_function_name(self, name):
        # ``function_name_map`` holds the CrossGL name of every function the program declares, and only declared
        # functions are written or called through it.
        return self.function_name_map[name]

    def register_global_identifier_renames(self, ast):
        for node in getattr(ast, "global_vars", []) or []:
            declaration = node.left if isinstance(node, AssignmentNode) else node
            if isinstance(declaration, VariableNode):
                self.register_identifier_declaration(declaration)
        for instance in self.glsl_block_instances(ast):
            self.register_identifier_declaration(instance)
        renames = self.identifier_rename_scopes[-1]
        for block in getattr(ast, "cbuffers", []) or []:
            # The members of a block are names of the module, spelled as the block declares them.
            for name, safe_name in self.struct_member_name_maps.get(
                block.name, {}
            ).items():
                if name != safe_name:
                    renames.setdefault(name, safe_name)

    def push_identifier_scope(self):
        self.identifier_rename_scopes.append({})
        self.identifier_used_name_scopes.append(set())

    def pop_identifier_scope(self):
        if len(self.identifier_rename_scopes) > 1:
            self.identifier_rename_scopes.pop()
        if len(self.identifier_used_name_scopes) > 1:
            self.identifier_used_name_scopes.pop()

    def register_identifier_declaration(self, node):
        name = getattr(node, "name", None)
        if not name:
            return name
        current_scope = self.identifier_rename_scopes[-1]
        if name in current_scope:
            return current_scope[name]
        safe_name = self.sanitize_crossgl_identifier(
            name, self.identifier_used_name_scopes[-1]
        )
        current_scope[name] = safe_name
        self.identifier_used_name_scopes[-1].add(safe_name)
        return safe_name

    def format_identifier(self, name):
        if not name:
            return name
        for scope in reversed(self.identifier_rename_scopes):
            if name in scope:
                return scope[name]
        return name

    def format_struct_declaration_name(self, node):
        generic_parameters = ""
        if getattr(node, "generic_parameters_from_prefix", False):
            generic_parameters = getattr(node, "generic_parameters", None) or ""
        name = getattr(self, "struct_name_map", {}).get(str(node.name))
        if name is None:
            name = self.format_identifier(node.name)
        return f"{name}{generic_parameters}"

    def collect_struct_member_name_maps(self, ast, local_structs=None):
        maps = {}
        for struct in getattr(ast, "structs", []) or []:
            self.collect_struct_member_name_map_from_node(struct, maps)
        for struct in local_structs or []:
            self.collect_struct_member_name_map_from_node(struct, maps)
        for cbuffer in getattr(ast, "cbuffers", []) or []:
            self.collect_struct_member_name_map_from_node(cbuffer, maps)
        for export in getattr(ast, "exports", []) or []:
            item = getattr(export, "item", None)
            if isinstance(item, StructNode):
                self.collect_struct_member_name_map_from_node(item, maps)
        return maps

    def collect_struct_member_name_map_from_node(self, struct, maps):
        used_names = set()
        member_names = {}
        for member in getattr(struct, "members", []) or []:
            name = getattr(member, "name", None)
            if not name:
                continue
            safe_name = self.sanitize_crossgl_identifier(name, used_names)
            member_names[name] = safe_name
            used_names.add(safe_name)
        if member_names:
            maps[struct.name] = member_names

        for nested in getattr(struct, "structs", []) or []:
            self.collect_struct_member_name_map_from_node(nested, maps)

    def format_struct_member_name(self, struct, member_name):
        struct_name = getattr(struct, "name", struct)
        # Members of a type the program does not declare (a vector's ``x``, a built-in structure's fields) keep
        # their name; the maps hold the declared structures' members.
        return renamed(self.struct_member_name_maps.get(struct_name, {}), member_name)

    def format_member_access_name(self, expr):
        object_type = self.unwrap_resource_container_type(
            self.expression_type(expr.object)
        )
        if object_type:
            member_map = self.struct_member_name_maps.get(object_type, {})
            if expr.member in member_map:
                return member_map[expr.member]
        if self.crossgl_identifier_needs_sanitizing(expr.member):
            return self.sanitize_crossgl_identifier(expr.member)
        return expr.member

    def sanitize_crossgl_identifier(self, name, used_names=None):
        used_names = used_names or set()
        safe_name = str(name)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", safe_name):
            safe_name = re.sub(r"\W+", "_", safe_name)
            if not safe_name or safe_name[0].isdigit():
                safe_name = f"_{safe_name}"

        if self.crossgl_identifier_needs_sanitizing(safe_name):
            safe_name = f"{safe_name}_"

        while (
            self.crossgl_identifier_needs_sanitizing(safe_name)
            or safe_name in used_names
        ):
            safe_name = f"{safe_name}_"
        return safe_name

    def crossgl_identifier_needs_sanitizing(self, name):
        return str(name) in self.CROSSGL_RESERVED_IDENTIFIERS

    def generate_export(self, exp):
        item = exp.item
        if isinstance(item, FunctionNode):
            return self.generate_function(item)
        if isinstance(item, StructNode):
            if self.is_forward_struct_declaration(item):
                return ""
            code = f"    struct {self.format_struct_declaration_name(item)} {{\n"
            code += self.generate_struct_members(item, 2)
            code += self.generate_struct_methods(item)
            code += "    }\n"
            return code
        if isinstance(item, (VariableNode, AssignmentNode)):
            return self.generate_global_variable(item)
        return ""

    def generate_numthreads_layout(self, func):
        numthreads = getattr(func, "numthreads", None)
        if not numthreads:
            return ""

        constants = {
            name: (spec_id, self.generate_expression(value, False))
            for name, (spec_id, value) in getattr(
                self, "specialization_constant_defaults", {}
            ).items()
        }
        layout = specialized_workgroup_layout(
            numthreads,
            getattr(self, "specialization_dependent_names", ()),
            constants,
        )
        return f"        layout({layout}) in;\n"

    def generate_cbuffers(self, ast):
        code = ""
        for node in ast.cbuffers:
            if isinstance(node, StructNode):
                if self.is_glsl_storage_block(node):
                    code += self.generate_glsl_storage_block(node)
                    continue
                metadata = self.format_variable_metadata(node)
                packoffsets = [
                    self.member_packoffset(member) for member in node.members
                ]
                if any(packoffsets):
                    # slangc places a packoffset member where DXC does, as the HLSL import reads it.
                    code += "    @ buffer_layout(hlsl_cbuffer)\n"
                code += f"    cbuffer {node.name}{metadata} {{\n"
                for member, packoffset in zip(node.members, packoffsets):
                    member_name = self.format_struct_member_name(node, member.name)
                    if packoffset:
                        code += f"        @ packoffset({packoffset})\n"
                    code += self.matrix_layout_attributes(member, 2)
                    code += (
                        f"        {self.map_type(member.vtype)} {member_name}"
                        f"{self.format_array_suffixes(member)}"
                        f"{self.format_member_offset(member)};\n"
                    )
                code += "    }\n"
        return code

    @staticmethod
    def member_packoffset(member):
        """The register a constant-buffer member's ``: packoffset(c<N>[.<component>])`` names, or None."""
        match = re.fullmatch(
            r"\s*packoffset\s*\(\s*(c\d+(?:\.[xyzw])?)\s*\)\s*",
            str(getattr(member, "semantic", None) or ""),
        )
        return match.group(1) if match else None

    @staticmethod
    def format_member_offset(member):
        """`` @offset(N)`` for a block member placed with ``[[vk::offset(N)]]``, else an empty string."""
        for attribute in getattr(member, "attributes", None) or []:
            if not isinstance(attribute, dict):
                continue
            name = str(attribute.get("name", "")).lower()
            arguments = attribute.get("arguments") or []
            if name == "vk::offset" and len(arguments) == 1:
                return f" @offset({arguments[0]})"
        return ""

    def is_glsl_storage_block(self, node):
        return getattr(node, "glsl_block_kind", None) == "buffer"

    def generate_glsl_storage_block(self, node):
        code = f"    struct {self.format_struct_declaration_name(node)} {{\n"
        code += self.generate_struct_members(node, 2)
        code += "    }\n"
        for instance in getattr(node, "instances", []) or []:
            code += f"    {self.generate_variable_declaration(instance)};\n"
        return code

    def generate_function(self, func, indent=1):
        """Render one Slang function node as a CrossGL function."""
        self.matrix_fill_result = func.return_type
        code = self.generate_function_attributes(func)
        code += " "
        code += "  " * indent
        self.push_identifier_scope()
        self.push_variable_type_scope(func.params)
        self.push_sampleable_resource_scope(func.params)
        self.push_storage_image_resource_scope(func.params)
        for param in func.params:
            self.register_identifier_declaration(param)
        function_qualifier = self.effective_function_qualifier(func)
        preserve_parameter_qualifiers = self.is_entry_like_function(func)
        unnamed_parameter_names = self.collect_unnamed_parameter_names(func.params)
        parameter_stage = function_qualifier
        if parameter_stage is None and func.name in self.patch_constant_function_names:
            # A hull stage's patch constant function reads the stage's InputPatch and OutputPatch.
            parameter_stage = "tessellation_control"
        params = ", ".join(
            self.generate_parameter(
                p,
                preserve_parameter_qualifiers,
                parameter_stage,
                unnamed_parameter_names.get(id(p)),
                parameter_index=index,
            )
            for index, p in enumerate(func.params)
        )
        semantic = (
            None
            if getattr(self, "module_has_explicit_stage_entries", False)
            and not self.is_entry_like_function(func)
            else self.map_semantic(getattr(func, "semantic", None))
        )
        semantic_suffix = f" {semantic}" if semantic else ""
        if self.should_preserve_slang_stage_entry_name(func, function_qualifier):
            written = self.format_function_name(func.name)
            semantic_suffix += f" @ {stage_entry_attribute(func.name, written)}"
        code += (
            f"    {self.map_type(func.return_type)} "
            f"{self.format_function_name(func.name)}"
            f"{self.format_function_generic_parameters(func)}"
            f"({params}){semantic_suffix} {{\n"
        )
        code += status_texel_declarations(
            self,
            lambda: self.generate_function_body(func.body, indent=indent + 1),
            indent + 1,
        )
        code += "    }\n\n"
        self.pop_storage_image_resource_scope()
        self.pop_sampleable_resource_scope()
        self.pop_variable_type_scope()
        self.pop_identifier_scope()
        return code

    def format_function_generic_parameters(self, func):
        """CrossGL's ``<T: IArithmetic, N>`` for the generic parameters of a Slang function, or ``""``.

        A type parameter keeps its interface constraint, which CrossGL reads as a bound that no generator emits, and
        its default type. A value parameter, Slang's ``let N : int``, is written as its name, which is how CrossGL
        declares one: each specialization substitutes the value it is called with. CrossGL has no default value of a
        value parameter and no variadic (``each T``) parameter, so those are refused.
        """
        generic_parameters = getattr(func, "generic_parameters", None)
        if not generic_parameters:
            return ""
        written = []
        for parameter in self.generic_type_arguments(f"_{generic_parameters}"):
            parameter = parameter.strip()
            words = parameter.split(None, 1)
            if words[0] == "each":
                raise SlangImportRefused(
                    [
                        f"variadic generic parameter '{parameter}' of function '{func.name}': CrossGL generic "
                        "parameters each take one type or value"
                    ]
                )
            if words[0] == "let" and len(words) == 2:
                declaration, _, default = words[1].partition("=")
                if default.strip():
                    raise SlangImportRefused(
                        [
                            f"default value of generic parameter '{parameter}' of function '{func.name}': CrossGL "
                            "generic value parameters have no default"
                        ]
                    )
                written.append(declaration.partition(":")[0].strip())
                continue
            declaration, _, default = parameter.partition("=")
            name, _, constraint = declaration.partition(":")
            value_declaration = name.split()
            if len(value_declaration) == 2:
                # The older value-parameter form, ``int R``, names its type first.
                if default.strip():
                    raise SlangImportRefused(
                        [
                            f"default value of generic parameter '{parameter}' of function '{func.name}': CrossGL "
                            "generic value parameters have no default"
                        ]
                    )
                written.append(value_declaration[1])
                continue
            text = name.strip()
            if constraint.strip():
                # Slang conjoins interfaces with ``&``; CrossGL lists a parameter's bounds with ``+``.
                bounds = [
                    self.map_type(bound.strip())
                    for bound in constraint.split("&")
                    if bound.strip()
                ]
                text += f": {' + '.join(bounds)}"
            if default.strip():
                text += f" = {self.map_type(default.strip())}"
            written.append(text)
        return f"<{', '.join(written)}>"

    def generate_function_attributes(self, func):
        """Carry the function attributes CrossGL keeps on an entry point.

        ``[WaveSize(...)]`` (the single and the range forms) is written as ``@ WaveSize(...)``, as the HLSL import
        writes it, so each target generator writes or refuses it instead of the lane count being dropped.
        """
        code = ""
        for attribute in getattr(func, "attributes", []) or []:
            if str(attribute.get("name", "")).lower() != "wavesize":
                continue
            arguments = [
                str(argument).strip()
                for argument in attribute.get("arguments", []) or []
            ]
            if arguments:
                code += f"    @ WaveSize({', '.join(arguments)})\n"
            else:
                code += "    @ WaveSize\n"
        return code

    def collect_unnamed_parameter_names(self, params):
        names = {}
        used_names = self.identifier_used_name_scopes[-1]
        for index, param in enumerate(params or []):
            if getattr(param, "name", None):
                continue
            safe_name = self.sanitize_crossgl_identifier(f"_param{index}", used_names)
            used_names.add(safe_name)
            names[id(param)] = safe_name
        return names

    def generate_parameter(
        self,
        param,
        preserve_qualifiers=False,
        function_qualifier=None,
        fallback_name=None,
        parameter_index=None,
    ):
        qualifier_prefix = self.format_parameter_qualifier_prefix(
            param, preserve_qualifiers
        )
        # ``out vertices V v[N]``, ``out indices``, ``out primitives`` and ``in payload P p``: the mesh roles the
        # HLSL importer writes as ``@ vertices out V v[N]`` and ``@ mesh_payload in P p``.
        role = slang_mesh_parameter_role(param, function_qualifier)
        if role is not None:
            qualifier_prefix = f"@ {role} {qualifier_prefix}"
        primitive = slang_geometry_primitive(param, function_qualifier)
        if primitive is not None:
            qualifier_prefix = f"{primitive} {qualifier_prefix}"
        if has_scalar_elements(param):
            qualifier_prefix = f"@ buffer_layout(hlsl_structured) {qualifier_prefix}"
        parameter_name = param.name or fallback_name or "_param"
        parameter_type = self.map_parameter_type(param.vtype, function_qualifier)
        array_suffix = self.format_array_suffixes(param)
        array_suffix += self.non_tessellation_patch_parameter_array_suffix(
            param.vtype, function_qualifier
        )
        parameter = (
            f"{qualifier_prefix}{parameter_type} "
            f"{self.format_identifier(parameter_name)}"
            f"{array_suffix}"
        )
        metadata = self.format_parameter_metadata(param)
        if metadata:
            parameter += metadata
        semantic = self.map_semantic(
            param.semantic,
            function_qualifier=function_qualifier,
            parameter=param,
        )
        semantic = placed_semantic(param, semantic)
        if semantic:
            parameter += f" {semantic}"
        elif param.semantic is None:
            ray_role = slang_ray_parameter_role(
                param, function_qualifier, parameter_index
            )
            if ray_role is not None:
                parameter += f" @ {ray_role}"
        return parameter

    def format_parameter_metadata(self, param):
        metadata = self.format_register_parameter_metadata(param)
        qualifiers = {str(item).lower() for item in param.qualifiers or []}
        if "uniform" in qualifiers:
            for attribute in getattr(param, "attributes", None) or []:
                arguments = attribute.get("arguments") or []
                if (
                    str(attribute.get("name", "")).lower() == "vk::binding"
                    and arguments
                ):
                    # ``[[vk::binding(3, 1)]] uniform StructuredBuffer<int> values`` of an entry point.
                    if len(arguments) > 1:
                        metadata += f" @set({arguments[1]})"
                    metadata += f" @binding({arguments[0]})"
        return metadata

    def format_register_parameter_metadata(self, param):
        register_name = getattr(param, "register", None)
        if not self.should_emit_register_metadata(register_name, param):
            return ""
        register_arguments = self.format_register_metadata_arguments(register_name)
        return f" @register({register_arguments})"

    def is_entry_like_function(self, func):
        return bool(
            self.effective_function_qualifier(func)
            or getattr(func, "name", None) == "main"
        )

    def should_preserve_slang_stage_entry_name(self, func, function_qualifier):
        return bool(function_qualifier and getattr(func, "name", None) != "main")

    def format_parameter_qualifier_prefix(self, param, preserve_qualifiers=False):
        names = {
            str(qualifier).lower()
            for qualifier in getattr(param, "qualifiers", []) or []
        }
        if names & {"ref", "__ref"}:
            # A Slang ref parameter names the caller's storage (Slang language reference, "ref" parameters);
            # CrossGL inout copies in and copies out, which differs whenever the argument aliases other storage.
            raise SlangImportRefused(
                [
                    f"ref parameter {param.name} binds the caller's storage; CrossGL "
                    "has only copy-in/copy-out inout parameters"
                ]
            )
        if not preserve_qualifiers:
            # out and inout carry the parameter's direction for every function, not only for entry points.
            allowed_qualifiers = {"out", "inout"}
        else:
            allowed_qualifiers = {"in", "out", "inout"} | self.interpolation_qualifiers
        qualifiers = [
            str(qualifier)
            for qualifier in getattr(param, "qualifiers", []) or []
            if str(qualifier).lower() in allowed_qualifiers
        ]
        return f"{' '.join(qualifiers)} " if qualifiers else ""

    def format_array_suffixes(self, node, is_main=False):
        sizes = getattr(node, "array_sizes", None)
        if not sizes:
            return ""
        parts = []
        for size in sizes:
            if size is None:
                parts.append("[]")
            else:
                parts.append(f"[{self.generate_expression(size, is_main)}]")
        return "".join(parts)

    def generate_function_body(
        self, body, indent=0, is_main=False, deferred_scopes=None
    ):
        code = ""
        deferred_scopes = deferred_scopes or []
        deferred_statements = []
        for stmt in body:
            while isinstance(stmt, CastNode) and str(stmt.target_type) == "void":
                # ``(void)f();`` evaluates its operand and drops the value.
                stmt = stmt.expression
            if isinstance(stmt, DeferNode):
                deferred_statements.append(stmt.body)
                continue
            if isinstance(stmt, StructNode) and getattr(
                stmt, "is_block_declaration", False
            ):
                code += self.generate_block_struct(stmt, indent)
                continue
            if isinstance(stmt, StructNode) and getattr(
                stmt, "is_local_declaration", False
            ):
                continue
            expanded_statement = self.generate_resource_get_dimensions_statement(
                stmt, indent, is_main
            )
            if expanded_statement is not None:
                code += expanded_statement
                continue
            if is_slang_marker_statement(stmt, self.user_function_names):
                # unused(x) and unmodified(x) are empty functions that only silence slangc's warnings.
                continue
            paired_statement = self.generate_paired_statement(stmt, indent, is_main)
            if paired_statement is not None:
                code += paired_statement
                continue
            lowered_sequence = self.generate_function_call_statement_sequence(
                stmt, indent
            )
            if lowered_sequence is not None:
                code += lowered_sequence
                continue
            texel_statement = self.generate_storage_image_statement(
                stmt, indent, is_main
            )
            if texel_statement is not None:
                code += self.generate_statement_label(stmt, indent)
                code += "    " * indent + texel_statement
                continue
            if isinstance(stmt, ReturnNode):
                code += self.generate_statement_label(stmt, indent)
                code += self.generate_deferred_scope_exits(
                    [*deferred_scopes, deferred_statements], indent, is_main
                )
                code += "    " * indent
                if not is_main:
                    if stmt.value is None:
                        code += "return;\n"
                    else:
                        value = self.filled_matrix(self.matrix_fill_result, stmt.value)
                        code += f"return {self.generate_expression(value, is_main)};\n"
                continue
            code += self.generate_statement_label(stmt, indent)
            code += "    " * indent
            if is_static_local(stmt):
                # The variable keeps its value from call to call (semantics/static_locals.py).
                code += "static "
            if isinstance(stmt, VariableNode):
                self.register_variable_type(stmt)
                self.register_sampleable_resource(stmt)
                self.register_storage_image_resource(stmt)
                self.register_identifier_declaration(stmt)
                code += (
                    f"{self.map_type(stmt.vtype)} {self.format_identifier(stmt.name)}"
                    f"{self.format_array_suffixes(stmt, is_main)};\n"
                )
            elif isinstance(stmt, AssignmentNode):
                if isinstance(stmt.left, VariableNode) and stmt.left.vtype:
                    self.register_variable_type(stmt.left)
                    self.register_sampleable_resource(stmt.left)
                    self.register_storage_image_resource(stmt.left)
                    self.register_identifier_declaration(stmt.left)
                matrix_write = self.matrix_component_statement(stmt, indent, is_main)
                if matrix_write is not None:
                    code += matrix_write
                else:
                    code += self.generate_assignment(stmt, is_main) + ";\n"
            elif isinstance(stmt, (FunctionCallNode, MethodCallNode, CallNode)):
                code += f"{self.generate_expression(stmt, is_main)};\n"
            elif isinstance(stmt, BinaryOpNode):
                code += f"{self.generate_expression(stmt, is_main)};\n"
            elif isinstance(stmt, UnaryOpNode):
                code += f"{self.generate_expression(stmt, is_main)};\n"
            elif isinstance(stmt, ForNode):
                code += stmt.loop_attribute + self.generate_for_loop(
                    stmt, indent, is_main, [*deferred_scopes, deferred_statements]
                )
            elif isinstance(stmt, WhileNode):
                code += stmt.loop_attribute + self.generate_while_loop(
                    stmt, indent, is_main, [*deferred_scopes, deferred_statements]
                )
            elif isinstance(stmt, DoWhileNode):
                code += stmt.loop_attribute + self.generate_do_while_loop(
                    stmt, indent, is_main, [*deferred_scopes, deferred_statements]
                )
            elif isinstance(stmt, SwitchNode):
                code += self.generate_switch_statement(
                    stmt, indent, is_main, [*deferred_scopes, deferred_statements]
                )
            elif isinstance(stmt, IfNode):
                code += self.generate_if_statement(
                    stmt, indent, is_main, [*deferred_scopes, deferred_statements]
                )
            elif isinstance(stmt, BreakNode):
                code += self.generate_jump_statement("break", stmt) + "\n"
            elif isinstance(stmt, ContinueNode):
                code += self.generate_jump_statement("continue", stmt) + "\n"
            elif isinstance(stmt, DiscardNode):
                code += "discard;\n"
            elif isinstance(stmt, TypedefNode):
                code += f"{self.generate_typedef(stmt)}\n"
            elif isinstance(stmt, BlockNode):
                code += self.generate_scoped_block(
                    stmt, indent, is_main, [*deferred_scopes, deferred_statements]
                )
            elif isinstance(
                stmt,
                (
                    ArrayAccessNode,
                    MemberAccessNode,
                    TernaryOpNode,
                    VectorConstructorNode,
                ),
            ):
                code += f"{self.generate_expression(stmt, is_main)};\n"
            elif isinstance(stmt, ASTNode):
                raise SlangImportRefused(
                    [f"statement {type(stmt).__name__} has no CrossGL equivalent"]
                )
        code += self.generate_deferred_bodies(deferred_statements, indent, is_main)
        return code

    def generate_scoped_block(self, node, indent, is_main, deferred_scopes):
        """Write a nested ``{ ... }`` as a CrossGL block, so its declarations end with it."""
        self.push_identifier_scope()
        self.push_variable_type_scope(())
        self.push_sampleable_resource_scope(())
        self.push_storage_image_resource_scope(())
        try:
            body = self.generate_function_body(
                node.statements, indent + 1, is_main, deferred_scopes
            )
        finally:
            self.pop_storage_image_resource_scope()
            self.pop_sampleable_resource_scope()
            self.pop_variable_type_scope()
            self.pop_identifier_scope()
        return "{\n" + body + "    " * indent + "}\n"

    def generate_struct_methods(self, node):
        """Write a structure's member functions as CrossGL member functions.

        CrossGL's struct_methods pass gives every target each one as a free function taking the receiver, which
        it passes ``inout`` when the body writes a member, as a ``[mutating]`` Slang method may. Constructors
        (``__init``) and operators (``operator()``) keep their own handling: a call of an operator CrossGL does
        not declare is refused where it is written.
        """
        code = ""
        for method in getattr(node, "methods", None) or []:
            if getattr(method, "is_subscript", False) or method.name == "__init":
                continue
            if not re.fullmatch(r"[A-Za-z_]\w*", str(method.name)):
                continue
            if getattr(method, "is_declaration", False):
                continue
            if getattr(method, "generic_parameters", None) or getattr(
                method, "is_generic", False
            ):
                raise SlangImportRefused(
                    [
                        f"member function '{method.name}' of Slang structure '{node.name}' is generic, "
                        "and a CrossGL member function takes no generic parameters"
                    ]
                )
            # The body reads the receiver's members by name, and calls name the method as written.
            function_names = self.function_name_map
            self.function_name_map = {**function_names, method.name: method.name}
            self.push_variable_type_scope(node.members)
            self.variable_type_scopes[-1]["this"] = node.name
            try:
                method_code = self.generate_function(method, indent=1)
            finally:
                self.pop_variable_type_scope()
                self.function_name_map = function_names
            if "static" in (getattr(method, "qualifiers", None) or []):
                method_code = re.sub(r"^(\s*)", r"\1static ", method_code, count=1)
            code += "".join(
                f"    {line}\n" if line.strip() else "\n"
                for line in method_code.rstrip("\n").splitlines()
            )
        return code

    def enumerator_reference(self, expr):
        """``E::A`` for Slang's ``E.A``: CrossGL names an enumerator through its enumeration with ``::``."""
        enum = expr.object
        if not isinstance(enum, VariableNode) or getattr(enum, "vtype", None):
            return None
        members = getattr(self, "enumerator_names", {}).get(enum.name)
        if not members or expr.member not in members:
            return None
        if self.lookup_variable_type(enum.name):
            # A variable named like the enumeration hides it.
            return None
        return f"{enum.name}::{expr.member}"

    def refuse_struct_subscripts(self, node):
        """Refuse a ``__subscript`` declaration: ``value[i, j]`` would then index a structure CrossGL cannot index."""
        subscripts = [
            method
            for method in getattr(node, "methods", None) or []
            if getattr(method, "is_subscript", False)
        ]
        if subscripts:
            raise SlangImportRefused(
                [
                    f"the __subscript of Slang structure '{node.name}' has no CrossGL form, so an index of a "
                    f"'{node.name}' value cannot be written"
                ]
            )

    def generate_block_struct(self, node, indent):
        """Write a structure declared in a function body as a CrossGL block-scoped structure."""
        unsupported = [
            label
            for label, field in (
                ("member functions", "methods"),
                ("nested type aliases", "typedefs"),
                ("nested enumerations", "enums"),
                ("nested structures", "structs"),
                ("generic parameters", "generic_parameters"),
                ("interface conformances", "conformances"),
            )
            if getattr(node, field, None)
        ]
        if unsupported:
            raise SlangImportRefused(
                [
                    f"Slang structure '{node.name}' declared in a function body has "
                    f"{' and '.join(unsupported)}, which a CrossGL block-scoped "
                    "structure does not carry"
                ]
            )
        pad = "    " * indent
        code = f"{pad}struct {self.format_struct_declaration_name(node)} {{\n"
        code += self.generate_struct_members(node, indent + 1)
        # The semicolon keeps a following statement from reading as a declarator.
        return code + f"{pad}}};\n"

    SCALAR_LITERAL_VECTOR_PREFIXES = (
        (re.compile(r"(?:0[xX][0-9a-fA-F]+|\d+)"), "ivec"),
        (re.compile(r"(?:0[xX][0-9a-fA-F]+|\d+)[uU]"), "uvec"),
        (re.compile(r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fF]?"), "vec"),
        (re.compile(r"true|false"), "bvec"),
    )

    def scalar_literal_swizzle(self, literal, member):
        """``0.xx`` swizzles the scalar literal 0 into a two-component vector, written ``ivec2(0)`` in CrossGL.

        HLSL, which Slang follows, lets a scalar take a swizzle of ``x`` or ``r`` components; CrossGL reads
        ``0.xx`` as the float ``0.`` followed by a name.
        """
        if not isinstance(member, str) or not re.fullmatch(r"x{1,4}|r{1,4}", member):
            return None
        for pattern, prefix in self.SCALAR_LITERAL_VECTOR_PREFIXES:
            if pattern.fullmatch(str(literal)):
                if len(member) == 1:
                    return str(literal)
                return f"{prefix}{len(member)}({literal})"
        return None

    def generate_statement_label(self, stmt, indent=0):
        # Slang has no goto, so a label is only the target of a labeled break or continue, which
        # generate_jump_statement refuses; a label no jump names has no effect and is not written.
        return ""

    def generate_jump_statement(self, keyword, node):
        target_label = getattr(node, "target_label", None)
        if not target_label:
            return f"{keyword};"
        raise SlangImportRefused(
            [
                f"'{keyword} {target_label}' leaves an enclosing labeled statement, and CrossGL has no "
                "labeled break or continue"
            ]
        )

    def format_label_identifier(self, label):
        return self.sanitize_crossgl_identifier(str(label), set())

    def generate_deferred_scope_exits(self, deferred_scopes, indent=0, is_main=False):
        code = ""
        for deferred_statements in reversed(deferred_scopes or []):
            code += self.generate_deferred_bodies(deferred_statements, indent, is_main)
        return code

    def generate_deferred_bodies(self, deferred_statements, indent=0, is_main=False):
        code = ""
        for deferred_body in reversed(deferred_statements or []):
            code += self.generate_function_body(deferred_body, indent, is_main)
        return code

    def generate_function_call_statement_sequence(self, stmt, indent=0):
        if not isinstance(stmt, FunctionCallNode) or stmt.args:
            return None
        function_name, is_hlsl_namespace_builtin = self.canonical_function_call_name(
            stmt.name
        )
        if not is_hlsl_namespace_builtin and stmt.name in self.user_function_names:
            return None
        sequence = self.function_statement_sequences.get(function_name)
        if sequence is None:
            return None
        indent_text = "    " * indent
        return "".join(f"{indent_text}{func_name}();\n" for func_name in sequence)

    def generate_paired_statement(self, stmt, indent=0, is_main=False):
        if not isinstance(stmt, FunctionCallNode):
            return None
        function_name, _ = self.canonical_function_call_name(stmt.name)
        stored = {
            "sincos": ("sin({})", "cos({})"),
            "asuint": ("unpackDouble2x32({}).x", "unpackDouble2x32({}).y"),
        }.get(function_name)
        if (
            stored is None
            or len(stmt.args) != 3
            or stmt.name in self.user_function_names
        ):
            return None
        # Slang declares the operand of ``sincos`` with the type of its results.
        raw_type = None
        if function_name == "asuint":
            raw_type = "double"
        elif isinstance(stmt.args[1], (VariableNode, MemberAccessNode)):
            raw_type = self.expression_type(stmt.args[1])
        return store_both_results(
            "    " * indent,
            (stmt.args[0], self.generate_expression(stmt.args[0], is_main)),
            raw_type and self.map_type(raw_type),
            [
                (target, self.generate_expression(target, is_main), result.format)
                for target, result in zip(stmt.args[1:], stored)
            ],
            self.user_function_names,
        )

    def generate_for_loop(self, node, indent, is_main, deferred_scopes=None):
        init = self.generate_for_clause(node.init, is_main)
        condition = self.generate_for_clause(node.condition, is_main)
        update = self.generate_for_clause(node.update, is_main)

        code = f"for ({init}; {condition}; {update}) {{\n"
        code += self.generate_function_body(
            node.body, indent + 1, is_main, deferred_scopes
        )
        code += "    " * indent + "}\n"
        return code

    def generate_for_clause(self, clause, is_main):
        if clause is None:
            return ""
        if isinstance(clause, list):
            rendered = [self.generate_expression(item, is_main) for item in clause]
            return ", ".join(self.for_clause_declarators(clause, rendered))
        return self.generate_expression(clause, is_main)

    def for_clause_declarators(self, clause, rendered):
        """``rendered`` with the type written once when ``clause`` declares several loop variables.

        Slang, like C, declares them with one type, ``int a = 0, b = n``, and so does CrossGL; a second ``int``
        in the list is a syntax error there.
        """
        declarations = [self.for_clause_declaration(item) for item in clause]
        first = declarations[0]
        if first is None:
            return rendered
        written = [rendered[0]]
        for declaration, text in zip(declarations[1:], rendered[1:]):
            prefix = f"{self.map_type(first.vtype)} "
            if (
                declaration is not None
                and declaration.vtype == first.vtype
                and text.startswith(prefix)
            ):
                text = text[len(prefix) :]
            written.append(text)
        return written

    @staticmethod
    def for_clause_declaration(item):
        """The declared variable of a for-clause item ``T x`` or ``T x = value``, else ``None``."""
        if isinstance(item, AssignmentNode):
            item = item.left
        if isinstance(item, VariableNode) and item.vtype:
            return item
        return None

    def generate_while_loop(self, node, indent, is_main, deferred_scopes=None):
        condition = self.generate_expression(node.condition, is_main)

        code = f"while ({condition}) {{\n"
        code += self.generate_function_body(
            node.body, indent + 1, is_main, deferred_scopes
        )
        code += "    " * indent + "}\n"
        return code

    def generate_do_while_loop(self, node, indent, is_main, deferred_scopes=None):
        condition = self.generate_expression(node.condition, is_main)

        code = "do {\n"
        code += self.generate_function_body(
            node.body, indent + 1, is_main, deferred_scopes
        )
        code += "    " * indent + f"}} while ({condition});\n"
        return code

    def generate_switch_statement(self, node, indent, is_main, deferred_scopes=None):
        expression = self.generate_expression(node.expression, is_main)

        code = f"switch ({expression}) {{\n"
        unlabeled_statements = getattr(node, "unlabeled_statements", []) or []
        if any(
            isinstance(statement, VariableNode) for statement in unlabeled_statements
        ):
            # A declaration there is in scope in the cases while its initializer never runs; CrossGL has no
            # statement before a switch's first label to hold it.
            raise SlangImportRefused(
                [
                    "a declaration before the first case label of a switch has no CrossGL form"
                ]
            )
        # The other statements before the first label never run (C11 6.8.4.2/4, which Slang and HLSL follow), so
        # no statement is written for them.
        ordered_cases = getattr(node, "ordered_cases", None)
        if ordered_cases is not None:
            for case in ordered_cases:
                if case.value is None:
                    code += "    " * (indent + 1) + "default:\n"
                else:
                    value = self.generate_expression(case.value, is_main)
                    code += "    " * (indent + 1) + f"case {value}:\n"
                code += self.generate_function_body(
                    case.body, indent + 2, is_main, deferred_scopes
                )
            code += "    " * indent + "}\n"
            return code

        for case in node.cases:
            value = self.generate_expression(case.value, is_main)
            code += "    " * (indent + 1) + f"case {value}:\n"
            code += self.generate_function_body(
                case.body, indent + 2, is_main, deferred_scopes
            )

        if node.default_case is not None:
            code += "    " * (indent + 1) + "default:\n"
            code += self.generate_function_body(
                node.default_case, indent + 2, is_main, deferred_scopes
            )

        code += "    " * indent + "}\n"
        return code

    def generate_if_statement(self, node, indent, is_main, deferred_scopes=None):
        binding = getattr(node, "if_binding", None)
        code = ""
        if binding is not None:
            code += self.generate_assignment(binding, is_main) + ";\n"
            code += "    " * indent

        condition = self.generate_expression(node.condition, is_main)

        code += f"if ({condition}) {{\n"
        code += self.generate_function_body(
            node.if_body, indent + 1, is_main, deferred_scopes
        )
        code += "    " * indent + "}"

        if node.else_body:
            if isinstance(node.else_body, IfNode):
                code += " else "
                code += self.generate_if_statement(
                    node.else_body, indent, is_main, deferred_scopes
                )
            else:
                code += " else {\n"
                code += self.generate_function_body(
                    node.else_body, indent + 1, is_main, deferred_scopes
                )
                code += "    " * indent + "}"

        code += "\n"
        return code

    def generate_ternary_expression(self, expr, is_main):
        expr = self.filled_branches(expr)
        condition = self.generate_expression(expr.condition, is_main)
        true_expr = self.generate_expression(expr.true_expr, is_main)
        false_expr = self.generate_expression(expr.false_expr, is_main)
        if isinstance(expr.condition, AssignmentNode):
            condition = f"({condition})"
        if isinstance(expr.true_expr, AssignmentNode):
            true_expr = f"({true_expr})"
        if isinstance(expr.false_expr, AssignmentNode):
            false_expr = f"({false_expr})"
        true_expr, false_expr = self.narrow_conditional_operands(
            expr, true_expr, false_expr
        )
        return f"({condition} ? {true_expr} : {false_expr})"

    def generate_assignment(self, node, is_main):
        if isinstance(node.left, VariableNode) and node.left.vtype:
            self.register_identifier_declaration(node.left)
        self.record_inferred_matrix_type(node)
        self.fill_assigned_matrix(node)
        lowered = self.matrix_assignment_expression(node, is_main)
        if lowered is not None:
            return lowered
        texel_store = self.generate_storage_image_texel_store(node, is_main)
        if texel_store is not None:
            return texel_store
        self.refuse_storage_image_texel_write(node.left)
        lhs = self.generate_expression(node.left, is_main)
        rhs = self.narrow_compound_right(
            node, self.generate_expression(node.right, is_main)
        )
        rhs = self.inferred_sign_value(node, rhs)
        op = node.operator
        return f"{lhs} {op} {rhs}"

    SHADER_RECORD_ATTRIBUTES = frozenset({"vk::shader_record", "shader_record"})
    # The record layout each ConstantBuffer layout argument gives; std140 is a constant buffer's default.
    SHADER_RECORD_LAYOUTS = {
        None: "std140",
        "DefaultDataLayout": "std140",
        "Std140DataLayout": "std140",
        "Std430DataLayout": "std430",
        "ScalarDataLayout": "scalar",
    }

    def generate_shader_record(self, node):
        """``[[vk::shader_record]] ConstantBuffer<T[, L]> name;`` as CrossGL's shader record block, or None.

        slangc places the record in the ShaderRecordBufferKHR storage class with the offsets of the constant
        buffer's layout argument ``L``: std140 by default, std430 for ``Std430DataLayout`` and scalar for
        ``ScalarDataLayout`` (slangc 2026.20). It does not know DXC's ``vk::shader_record_ext`` spelling.
        """
        if not any(
            str(attribute.get("name", "")).lower() in self.SHADER_RECORD_ATTRIBUTES
            for attribute in getattr(node, "attributes", None) or []
        ):
            return None
        match = re.fullmatch(
            r"\s*ConstantBuffer\s*<\s*(\w+)\s*(?:,\s*(\w+)\s*)?>\s*",
            str(getattr(node, "vtype", "")),
        )
        if isinstance(node, AssignmentNode) or match is None or node.array_sizes:
            raise SlangImportRefused(
                [
                    f"shader record '{getattr(node, 'name', node)}' is not a ConstantBuffer<T>, the only "
                    "shader record declaration CrossGL reads"
                ]
            )
        layout = block_layout(node) or self.SHADER_RECORD_LAYOUTS.get(match.group(2))
        if layout is None:
            raise SlangImportRefused(
                [
                    f"shader record '{node.name}' has the layout '{match.group(2)}', which is none of "
                    "DefaultDataLayout, Std140DataLayout, Std430DataLayout and ScalarDataLayout"
                ]
            )
        record_type = self.map_type(match.group(1))
        name = self.format_identifier(node.name)
        return (
            f"    {record_type} {name} @glsl_buffer_block(shaderRecordEXT, {layout});\n"
        )

    def generate_global_variable(self, node):
        declaration = node.left if isinstance(node, AssignmentNode) else node
        shader_record = self.generate_shader_record(declaration)
        if shader_record is not None:
            return shader_record
        layout = self.matrix_layout_attributes(declaration, 1)
        self.track_specialization_dependence(node)
        if isinstance(node, AssignmentNode):
            left = self.generate_variable_declaration(
                node.left, has_initializer=True, initializer=node.right
            )
            self.fill_assigned_matrix(node)
            right = self.matrix_initializer_expression(
                node.left.vtype,
                len(getattr(node.left, "array_sizes", None) or []),
                node.right,
                False,
            )
            if right is None:
                right = self.generate_expression(node.right, False)
            return f"{layout}    {left} {node.operator} {right};\n"
        return f"{layout}    {self.generate_variable_declaration(node)};\n"

    def generate_variable_declaration(
        self, node, has_initializer=False, initializer=None
    ):
        qualifiers = self.format_global_variable_qualifiers(
            node, has_initializer=has_initializer
        )
        if qualifiers:
            qualifiers += " "
        variable_type = self.resolve_variable_declaration_type(node, initializer)
        return (
            f"{qualifiers}{self.map_type(variable_type)} "
            f"{self.format_identifier(node.name)}{self.format_array_suffixes(node)}"
            f"{self.format_variable_metadata(node)}"
        )

    def resolve_variable_declaration_type(self, node, initializer=None):
        vtype = getattr(node, "vtype", None)
        storage_modifier = getattr(node, "storage_modifier", None)
        if vtype in {"let", "var"} and storage_modifier in {"let", "var"}:
            inferred_type = self.infer_type_from_initializer(initializer)
            if inferred_type is not None:
                return inferred_type
        return vtype

    def infer_type_from_initializer(self, initializer):
        if isinstance(initializer, VectorConstructorNode):
            return initializer.type_name
        return self.integer_sign_type(initializer)

    def format_global_variable_qualifiers(self, node, has_initializer=False):
        if not has_initializer and any(
            str(qualifier).lower() == "extern"
            for qualifier in getattr(node, "qualifiers", []) or []
        ):
            # Slang link-time constants (``extern static const``) take their value from another module when the
            # program is linked, or the one they are declared with; CrossGL has no declaration whose value is supplied that way.
            raise SlangImportRefused(
                [
                    f"extern global {node.name} is a link-time constant; CrossGL has "
                    "no declaration whose value another module supplies"
                ]
            )
        allowed_qualifiers = {"groupshared", "static", "const", "constexpr"}
        excluded_qualifiers = set()
        if not has_initializer and self.is_plain_uninitialized_const_global(node):
            # CrossGL requires plain top-level const declarations to carry an
            # initializer; static const declarations are accepted and can keep
            # their original storage semantics.
            excluded_qualifiers = {"const"}
        return self.format_ordered_storage_qualifiers(
            node, allowed_qualifiers, excluded_qualifiers=excluded_qualifiers
        )

    def is_plain_uninitialized_const_global(self, node):
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(node, "qualifiers", []) or []
        }
        return "const" in qualifiers and "static" not in qualifiers

    def generate_struct_members(self, node, indent):
        """The member lines of a structure, its bit-fields laid out as slangc lays them out."""
        pad = "    " * indent
        bit_fields = BitFieldRun(
            self.map_type, self.generate_expression, splits_on_type_size=False
        )
        code = ""
        for member in node.members:
            width = getattr(member, "bit_width", None)
            for line in bit_fields.before(member, self.map_type(member.vtype)):
                code += f"{pad}{line}\n"
            if width is not None and self.generate_expression(width) == "0":
                # Slang names the bit-field of width 0 that ends a storage unit.
                code += f"{pad}{self.map_type(member.vtype)} : 0;\n"
                continue
            code += self.matrix_layout_attributes(member, indent)
            code += f"{pad}{self.generate_struct_member(node, member)};\n"
        return code

    def generate_struct_member(self, struct_node, member):
        qualifiers = self.format_struct_member_qualifiers(member)
        if qualifiers:
            qualifiers += " "
        member_name = self.format_struct_member_name(struct_node, member.name)
        declaration = (
            f"{qualifiers}{self.map_type(member.vtype)} {member_name}"
            f"{self.format_array_suffixes(member)}"
            f"{self.format_member_offset(member)}"
        )
        if getattr(member, "bit_width", None) is not None:
            declaration += f" : {self.generate_expression(member.bit_width)}"
        if getattr(member, "value", None) is not None:
            declaration += f" = {self.generate_expression(member.value)}"
        stage = "vertex" if struct_node.name in self.vertex_input_structs else None
        semantic = placed_semantic(member, self.map_semantic(member.semantic, stage))
        if semantic:
            declaration += f" {semantic}"
        return declaration

    def format_struct_member_qualifiers(self, member):
        allowed_qualifiers = {"static", "const"} | self.interpolation_qualifiers
        return self.format_ordered_storage_qualifiers(member, allowed_qualifiers)

    def format_ordered_storage_qualifiers(
        self, node, allowed_qualifiers, excluded_qualifiers=None
    ):
        allowed = {str(qualifier).lower() for qualifier in allowed_qualifiers}
        excluded = {
            str(qualifier).lower() for qualifier in excluded_qualifiers or set()
        }
        qualifiers = [
            (index, str(qualifier))
            for index, qualifier in enumerate(getattr(node, "qualifiers", []) or [])
            if str(qualifier).lower() in allowed
            and str(qualifier).lower() not in excluded
        ]
        storage_order = {
            "groupshared": 0,
            "static": 1,
            "const": 2,
            "constexpr": 3,
        }
        return " ".join(
            qualifier
            for _index, qualifier in sorted(
                qualifiers,
                key=lambda item: (
                    storage_order.get(item[1].lower(), len(storage_order)),
                    item[0],
                ),
            )
        )

    def format_variable_metadata(self, node):
        metadata = []
        seen = set()

        def append_metadata(key, text):
            if key in seen:
                return
            seen.add(key)
            metadata.append(text)

        for qualifier in getattr(node, "qualifiers", []) or []:
            qualifier_name = str(qualifier).strip().lower()
            if qualifier_name == "in":
                append_metadata("stage_io", "@input")
            elif qualifier_name == "out":
                append_metadata("stage_io", "@output")
            elif qualifier_name == "globallycoherent":
                # A UAV coherent across the device, as the HLSL importer writes it.
                append_metadata("globallycoherent", "@globallycoherent")

            for name, value in self.layout_metadata_entries(qualifier):
                if name in {"set", "group"} and value:
                    append_metadata("set", f"@set({value})")
                elif name == "binding" and value:
                    append_metadata("binding", f"@binding({value})")
                elif name == "location" and value:
                    append_metadata("location", f"@location({value})")
                elif name == "index" and value:
                    append_metadata("index", f"@index({value})")
                elif name == "push_constant":
                    append_metadata("push_constant", "@push_constant")

        if getattr(node, "glsl_block_kind", None) == "buffer":
            layout = self.glsl_buffer_block_layout(node)
            append_metadata("glsl_buffer_block", f"@glsl_buffer_block({layout})")

        for attribute in getattr(node, "attributes", []) or []:
            name = str(attribute.get("name", "")).lower()
            arguments = attribute.get("arguments", [])
            if name == "vk::binding" and arguments:
                if len(arguments) > 1:
                    append_metadata("set", f"@set({arguments[1]})")
                append_metadata("binding", f"@binding({arguments[0]})")
            elif name == VULKAN_SLOT_ATTRIBUTE:
                append_metadata("vk_binding", f"@vk_binding({', '.join(arguments)})")
            elif name == "vk::location" and arguments:
                append_metadata("location", f"@location({arguments[0]})")
            elif name == "vk::index" and arguments:
                append_metadata("index", f"@index({arguments[0]})")
            elif name == "vk::input_attachment_index" and arguments:
                append_metadata(
                    "input_attachment_index", f"@input_attachment_index({arguments[0]})"
                )
            elif name == "vk::push_constant":
                append_metadata("push_constant", "@push_constant")

        if is_rasterizer_ordered_declaration(node):
            # HLSL's rasterizer-ordered view, as the HLSL importer writes it.
            append_metadata("rasterizer_ordered", "@rasterizer_ordered")

        if block_layout(node):
            append_metadata("buffer_layout", f"@buffer_layout({block_layout(node)})")
        if has_scalar_elements(node):
            append_metadata("buffer_layout", "@buffer_layout(hlsl_structured)")

        for text in self.storage_image_format_metadata(node):
            append_metadata(text.split("(", 1)[0], text)

        specialization = getattr(self, "specialization_constant_ids", {}).get(id(node))
        if specialization is not None and specialization[0] is node:
            append_metadata("constant_id", f"@constant_id({specialization[1]})")

        register_name = getattr(node, "register", None)
        if self.should_emit_register_metadata(register_name, node):
            register_arguments = self.format_register_metadata_arguments(register_name)
            append_metadata("register", f"@register({register_arguments})")

        if not metadata:
            return ""
        return " " + " ".join(metadata)

    def track_specialization_dependence(self, node):
        """Record a global that is, or is initialized from, a specialization constant."""
        names = getattr(self, "specialization_dependent_names", None)
        if names is None:
            return
        declaration = node.left if isinstance(node, AssignmentNode) else node
        specialization = self.specialization_constant_ids.get(id(declaration))
        dependent = specialization is not None and specialization[0] is declaration
        if not dependent and isinstance(node, AssignmentNode) and names:
            initializer = self.generate_expression(node.right, False)
            dependent = any(
                name in names for name in re.findall(r"[A-Za-z_]\w*", initializer)
            )
        if dependent:
            names.add(declaration.name)
            names.add(self.format_identifier(declaration.name))

    def glsl_buffer_block_layout(self, node):
        for qualifier in getattr(node, "qualifiers", []) or []:
            for name, _value in self.layout_metadata_entries(qualifier):
                if name in {"std140", "std430", "scalar"}:
                    return name
        return "std430"

    def layout_metadata_entries(self, qualifier):
        text = str(qualifier).strip()
        if not text.lower().startswith("layout(") or not text.endswith(")"):
            return []

        inner = text[text.find("(") + 1 : -1]
        entries = []
        for entry in self.split_top_level_commas(inner):
            if not entry:
                continue
            if "=" in entry:
                name, value = entry.split("=", 1)
                entries.append((name.strip().lower(), value.strip()))
            else:
                entries.append((entry.strip().lower(), None))
        return entries

    def split_top_level_commas(self, text):
        parts = []
        current = []
        depth = 0
        for char in str(text):
            if char in "([{<":
                depth += 1
            elif char in ")]}>" and depth > 0:
                depth -= 1

            if char == "," and depth == 0:
                parts.append("".join(current).strip())
                current = []
                continue
            current.append(char)

        if current or not parts:
            parts.append("".join(current).strip())
        return parts

    def should_emit_register_metadata(self, register_name, node=None):
        if not register_name:
            return False
        register_name = str(register_name).strip().lower()
        if re.match(r"^[tsu]\d", register_name):
            return True
        if not re.match(r"^b\d", register_name):
            return False
        if getattr(node, "buffer_kind", None) in {"cbuffer", "tbuffer"}:
            return True
        node_type = getattr(node, "vtype", None)
        if not node_type:
            return False
        base_type = str(node_type).strip().split("<", 1)[0].strip()
        return base_type in {"ConstantBuffer", "ParameterBlock"}

    def format_register_metadata_arguments(self, register_name):
        return ", ".join(self.split_top_level_commas(str(register_name)))

    def binary_precedence(self, op):
        return self.BINARY_PRECEDENCE.get(op, 0)

    def binary_child_needs_parentheses(self, parent_op, child, is_right_child=False):
        if isinstance(child, AssignmentNode):
            return True
        if not isinstance(child, BinaryOpNode):
            return False

        parent_precedence = self.binary_precedence(parent_op)
        child_precedence = self.binary_precedence(child.op)
        if child_precedence < parent_precedence:
            return True
        if child_precedence > parent_precedence:
            return False
        return is_right_child and (
            parent_op not in self.ASSOCIATIVE_BINARY_OPS or child.op != parent_op
        )

    def generate_binary_expression(self, expr, is_main):
        raw_left = self.generate_expression(expr.left, is_main)
        raw_right = self.generate_expression(expr.right, is_main)
        signs = self.integer_sign_operands(expr, raw_left, raw_right)
        if signs is not None:
            return f"{signs[0]} {expr.op} {signs[1]}"
        left, right = self.narrow_binary_operands(expr, raw_left, raw_right)
        if (
            left is raw_left
            and not self.narrow_result_wrapped(expr.left)
            and self.binary_child_needs_parentheses(expr.op, expr.left)
        ):
            left = f"({left})"
        if (
            right is raw_right
            and not self.narrow_result_wrapped(expr.right)
            and self.binary_child_needs_parentheses(expr.op, expr.right, True)
        ):
            right = f"({right})"
        product = self.matrix_product_expression(expr, left, right)
        if product is not None:
            return product
        return self.narrow_binary_result(expr, f"{left} {expr.op} {right}")

    def maybe_parenthesize_expression(self, expr, rendered):
        if isinstance(expr, (AssignmentNode, BinaryOpNode, TernaryOpNode)):
            return f"({rendered})"
        return rendered

    def generate_hlsl_mul_call(self, expr, is_main, function_name=None):
        function_name = function_name or expr.name
        if (
            function_name != "mul"
            or len(expr.args) != 2
            or expr.name in self.user_function_names
        ):
            return None

        left = self.generate_expression(expr.args[0], is_main)
        right = self.generate_expression(expr.args[1], is_main)
        if self.multiplies_vectors(expr.args):
            return f"dot({left}, {right})"
        left = self.maybe_parenthesize_expression(expr.args[0], left)
        right = self.maybe_parenthesize_expression(expr.args[1], right)
        return f"({left} * {right})"

    def generate_mad_call(self, expr, is_main, function_name=None):
        function_name = function_name or expr.name
        if (
            function_name != "mad"
            or len(expr.args) != 3
            or expr.name in self.user_function_names
        ):
            return None

        multiplier = self.generate_expression(expr.args[0], is_main)
        multiplicand = self.generate_expression(expr.args[1], is_main)
        addend = self.generate_expression(expr.args[2], is_main)
        multiplier = self.maybe_parenthesize_expression(expr.args[0], multiplier)
        multiplicand = self.maybe_parenthesize_expression(expr.args[1], multiplicand)
        addend = self.maybe_parenthesize_expression(expr.args[2], addend)
        return f"(({multiplier} * {multiplicand}) + {addend})"

    def refuse_array_cast(self, expr):
        """Refuse a cast to an array type other than ``(T[N])0``, the zero-filled array.

        HLSL fills every element from a scalar operand, but Slang fills only the
        first: ``(float[3])x`` is ``{x, 0, 0}``, and an array operand is copied.
        Only a literal zero means the same on both readings. slangc rejects a
        cast to an array of arrays such as ``(float[2][3])0``.
        """
        if "][" in expr.target_type:
            reason = "slangc rejects a cast to an array of arrays"
        elif not self.is_zero_literal(expr.expression):
            reason = (
                "only a literal zero operand, the zero-filled array, is imported; "
                "Slang fills only the first element from a scalar"
            )
        else:
            return
        raise SlangImportRefused(
            [f"cast to the array type {expr.target_type}: {reason}"]
        )

    @staticmethod
    def is_zero_literal(value):
        """Whether ``value`` is a numeric literal equal to zero, such as ``0``, ``0.0f`` or ``0u``."""
        if not isinstance(value, str):
            return False
        text = value.lower()
        try:
            if text.startswith(("0x", "0b")):
                return int(text.rstrip("ul"), 0) == 0
            return Decimal(text.rstrip("fhul")) == 0
        except (ValueError, InvalidOperation):
            return False

    def generate_expression(self, expr, is_main=False):
        """Render a Slang backend expression node as CrossGL syntax."""
        if isinstance(expr, str):
            return self.normalize_numeric_literal(expr)
        elif isinstance(expr, VariableNode):
            if expr.vtype:
                self.register_identifier_declaration(expr)
                return (
                    f"{self.map_type(expr.vtype)} {self.format_identifier(expr.name)}"
                    f"{self.format_array_suffixes(expr, is_main)}"
                )
            return self.format_expression_identifier(expr.name)
        elif isinstance(expr, BinaryOpNode):
            return self.generate_binary_expression(expr, is_main)
        elif isinstance(expr, AssignmentNode):
            self.fill_assigned_matrix(expr)
            lowered = self.matrix_assignment_expression(expr, is_main)
            if lowered is not None:
                return lowered
            self.refuse_storage_image_texel_write(expr.left)
            left = self.generate_expression(expr.left, is_main)
            right = self.generate_expression(expr.right, is_main)
            right = self.narrow_compound_right(expr, right)
            return f"{left} {expr.operator} {right}"
        elif isinstance(expr, CastNode):
            matrix_cast = self.matrix_cast_expression(expr, is_main)
            if matrix_cast is not None:
                return matrix_cast
            value = self.generate_expression(expr.expression, is_main)
            base_type, bracket, array_suffix = expr.target_type.partition("[")
            if bracket:
                self.refuse_array_cast(expr)
                # `(float4[2])0` keeps its array suffix after the mapped element type.
                return f"{self.map_type(base_type)}[{array_suffix}({value})"
            return converted_value(self.map_type(expr.target_type), value)
        elif isinstance(expr, UnaryOpNode):
            self.refuse_matrix_row_update(expr)
            if expr.op in {
                "POST_INCREMENT",
                "POST_DECREMENT",
                "PRE_INCREMENT",
                "PRE_DECREMENT",
            }:
                self.refuse_storage_image_texel_write(expr.operand)
            operand = self.generate_expression(expr.operand, is_main)
            if isinstance(expr.operand, (AssignmentNode, BinaryOpNode)) or (
                # -(-x) written --x would read as a decrement; !(!b) and ~(~k) keep their parentheses too.
                isinstance(expr.operand, UnaryOpNode)
                and expr.op not in {"POST_INCREMENT", "POST_DECREMENT"}
            ):
                operand = f"({operand})"
            if expr.op == "POST_INCREMENT":
                return f"{operand}++"
            if expr.op == "POST_DECREMENT":
                return f"{operand}--"
            if expr.op == "PRE_INCREMENT":
                return f"++{operand}"
            if expr.op == "PRE_DECREMENT":
                return f"--{operand}"
            gap = " " if operand.startswith(expr.op) else ""
            return self.narrow_unary_result(expr, f"{expr.op}{gap}{operand}")
        elif isinstance(expr, FunctionCallNode):
            function_name, is_hlsl_namespace_builtin = (
                self.canonical_function_call_name(expr.name)
            )
            if function_name not in self.user_function_names:
                function_name = sized_vector_names(function_name)
            if is_pointer_type(function_name) and len(expr.args) == 1:
                value = self.generate_expression(expr.args[0], is_main)
                return converted_value(self.map_type(function_name), value)
            matrix_value = self.matrix_constructor_expression(
                function_name, expr.args, is_main
            )
            if matrix_value is not None:
                return matrix_value
            interlocked = self.generate_interlocked_call(expr, function_name, is_main)
            if interlocked is not None:
                return interlocked
            mul_call = self.generate_hlsl_mul_call(expr, is_main, function_name)
            if mul_call is not None:
                return mul_call
            mad_call = self.generate_mad_call(expr, is_main, function_name)
            if mad_call is not None:
                return mad_call
            rendered_args = [
                self.generate_expression(arg, is_main)
                for arg in self.filled_arguments(expr.name, expr.args)
            ]
            bitcast_call = self.generate_bitcast_intrinsic_call(
                function_name,
                expr.args,
                rendered_args,
                is_hlsl_namespace_builtin or expr.name not in self.user_function_names,
            )
            if bitcast_call is not None:
                return bitcast_call
            if is_hlsl_namespace_builtin or expr.name not in self.user_function_names:
                cast_call = crossgl_slang_cast_call(
                    self, function_name, expr.args, rendered_args
                )
                if cast_call is not None:
                    return cast_call
            args = ", ".join(rendered_args)
            if is_hlsl_namespace_builtin or expr.name not in self.user_function_names:
                wave_call = crossgl_slang_wave_call(function_name, rendered_args)
                if wave_call is not None:
                    return wave_call
            if (
                function_name in CUDA_THREAD_BUILTINS
                and not expr.args
                and (
                    is_hlsl_namespace_builtin
                    or expr.name not in self.user_function_names
                )
            ):
                return CUDA_THREAD_BUILTINS[function_name]
            if (
                function_name in SLANG_CLOCK_IMPORTS
                and not expr.args
                and (
                    is_hlsl_namespace_builtin
                    or expr.name not in self.user_function_names
                )
            ):
                return SLANG_CLOCK_IMPORTS[function_name]
            if (
                function_name == "saturate"
                and len(expr.args) == 1
                and (
                    is_hlsl_namespace_builtin
                    or expr.name not in self.user_function_names
                )
            ):
                return f"clamp({args}, 0.0, 1.0)"
            if (
                function_name == "rcp"
                and len(expr.args) == 1
                and (
                    is_hlsl_namespace_builtin
                    or expr.name not in self.user_function_names
                )
            ):
                value = self.generate_expression(expr.args[0], is_main)
                value = self.maybe_parenthesize_expression(expr.args[0], value)
                return f"(1.0 / {value})"
            if (
                function_name == "select"
                and len(expr.args) == 3
                and (
                    is_hlsl_namespace_builtin
                    or expr.name not in self.user_function_names
                    or select_call_is_builtin(self, expr, f"select({args})")
                )
            ):
                # Slang select(cond, t, f) is HLSL's; CrossGL select(f, t, cond) is MSL's.
                condition, true_value, false_value = converted_select_arms(
                    self, expr.args, rendered_args
                )
                return f"select({false_value}, {true_value}, {condition})"
            if is_hlsl_namespace_builtin or expr.name not in self.user_function_names:
                for import_call in (
                    crossgl_half_unpack_call,
                    crossgl_ray_hit_call,
                    crossgl_resident_call,
                ):
                    imported = import_call(function_name, rendered_args)
                    if imported is not None:
                        return imported
                if len(expr.args) == 1:
                    pi_call = crossgl_pi_function_call(
                        function_name,
                        self.maybe_parenthesize_expression(
                            expr.args[0], rendered_args[0]
                        ),
                        is_double_operand(self, expr.args[0]),
                    )
                    if pi_call is not None:
                        return pi_call
            generic_type_name = self.map_generic_vector_or_matrix_type(function_name)
            if not generic_type_name:
                self._check_unresolvable_generic_vector_or_matrix(function_name)
            if not is_hlsl_namespace_builtin and expr.name in self.user_function_names:
                return user_function_call(self, expr, rendered_args)
            if generic_type_name:
                name = generic_type_name
            elif function_name in getattr(self, "struct_name_map", {}):
                name = self.struct_name_map[function_name]
            elif function_name in self.type_map and function_name[:1].islower():
                name = self.map_type(function_name)
            else:
                name = self.crossgl_intrinsic_name(function_name, expr.args)
            return f"{name}({args})"
        elif isinstance(expr, MethodCallNode):
            obj = self.generate_expression(expr.object, is_main)
            if obj.startswith("*"):
                obj = f"({obj})"
            image_call = self.generate_storage_image_method_call(expr, obj, is_main)
            if image_call is not None:
                return image_call

            byte_address_atomic = self.generate_byte_address_interlocked_call(
                expr, obj, is_main
            )
            if byte_address_atomic is not None:
                return byte_address_atomic
            byte_address_buffer_call = self.generate_byte_address_buffer_method_call(
                expr, obj, is_main
            )
            if byte_address_buffer_call is not None:
                return byte_address_buffer_call

            texture_call = self.generate_texture_method_call(expr, obj, is_main)
            if texture_call is not None:
                return texture_call

            buffer_call = self.generate_structured_buffer_method_call(
                expr, obj, is_main
            )
            if buffer_call is not None:
                return buffer_call

            args = ", ".join(
                self.generate_expression(arg, is_main)
                for arg in self.filled_arguments(expr.method, expr.args, expr.object)
            )
            return f"{obj}.{expr.method}({args})"
        elif isinstance(expr, CallNode):
            callee = self.generate_expression(expr.callee, is_main)
            args = ", ".join(
                self.generate_expression(arg, is_main) for arg in expr.args
            )
            return f"{callee}({args})"
        elif isinstance(expr, MemberAccessNode):
            qualified_name = self.member_access_qualified_name(expr)
            if qualified_name and self.lookup_variable_type(qualified_name):
                return self.format_identifier(qualified_name)
            enumerator = self.enumerator_reference(expr)
            if enumerator is not None:
                return enumerator
            matrix_member = self.matrix_member_expression(expr, is_main)
            if matrix_member is not None:
                return matrix_member
            texel_swizzle = self.generate_storage_image_texel_swizzle(expr, is_main)
            if texel_swizzle is not None:
                return texel_swizzle
            obj = self.generate_expression(expr.object, is_main)
            literal_swizzle = self.scalar_literal_swizzle(obj, expr.member)
            if literal_swizzle is not None:
                return literal_swizzle
            if isinstance(
                expr.object, (AssignmentNode, BinaryOpNode, TernaryOpNode, UnaryOpNode)
            ):
                obj = f"({obj})"
            return f"{obj}.{self.format_member_access_name(expr)}"
        elif isinstance(expr, ArrayAccessNode):
            matrix_index = self.matrix_index_expression(expr, is_main)
            if matrix_index is not None:
                return matrix_index
            texel_load = self.generate_storage_image_texel_load(expr, is_main)
            if texel_load is not None:
                return texel_load
            texel = texel_subscript(self, expr, is_main)
            if texel is not None:
                return texel
            array = self._postfix_operand(expr.array, is_main)
            index = self.generate_subscript_index(expr.index, is_main)
            return f"{array}[{index}]"
        elif isinstance(expr, TernaryOpNode):
            return self.generate_ternary_expression(expr, is_main)
        elif isinstance(expr, InitializerListNode):
            elements = ", ".join(
                self.generate_expression(element, is_main) for element in expr.elements
            )
            return f"{{{elements}}}"
        elif isinstance(expr, VectorConstructorNode):
            matrix_value = self.matrix_constructor_expression(
                expr.type_name, expr.args, is_main
            )
            if matrix_value is not None:
                return matrix_value
            args = ", ".join(
                self.generate_expression(arg, is_main) for arg in expr.args
            )
            return f"{self.map_type(expr.type_name)}({args})"
        elif isinstance(expr, ParenthesizedCommaNode):
            expressions = ", ".join(
                self.generate_expression(item, is_main) for item in expr.expressions
            )
            return f"({expressions})"
        else:
            return str(expr)

    def generate_subscript_index(self, index, is_main=False):
        if index is None:
            return ""
        if isinstance(index, ParenthesizedCommaNode):
            return ", ".join(
                self.generate_expression(item, is_main) for item in index.expressions
            )
        return self.generate_expression(index, is_main)

    def format_expression_identifier(self, name):
        name = self.format_identifier(name)
        return self.normalize_scoped_generic_expression_identifier(name)

    def normalize_scoped_generic_expression_identifier(self, name):
        return re.sub(r"(?<=>)::(?=[A-Za-z_])", ".", str(name))

    def normalize_numeric_literal(self, value):
        if not isinstance(value, str):
            return value
        hex_float_match = self.HEX_FLOAT_NUMERIC_LITERAL.match(value)
        if hex_float_match:
            return self.normalize_hex_float_literal(hex_float_match.group("body"))

        hex_match = self.HEX_NUMERIC_LITERAL.match(value)
        if hex_match:
            return self.normalize_integer_suffix(
                hex_match.group("body"), hex_match.group("suffix")
            )

        match = self.DECIMAL_NUMERIC_LITERAL.match(value)
        if not match:
            return value

        body = match.group("body")
        suffix = match.group("suffix")
        float_suffix = any(char in "fFhH" for char in suffix)
        integer_suffix = "".join(char for char in suffix if char not in "fFhH")
        float_like = "." in body or "e" in body.lower() or float_suffix
        if not float_like and integer_suffix:
            return crossgl_legacy_octal(
                self.normalize_integer_suffix(body, integer_suffix)
            )
        if not float_like:
            return crossgl_legacy_octal(value)
        if integer_suffix.lower() == "l" and all(char in "lLfF" for char in suffix):
            # slangc types a floating literal suffixed l, L or lf as double. CrossGL rounds an unsuffixed literal
            # once to its context's type, and a double constructor's argument is a double context.
            try:
                return f"double({format(Decimal(body), 'f')})"
            except InvalidOperation:
                return value
        if integer_suffix:
            return value

        try:
            decimal_value = Decimal(body)
        except InvalidOperation:
            return value
        check_float_literal_range(value, decimal_value, suffix)
        normalized = format(decimal_value, "f")

        if "." not in normalized:
            normalized = f"{normalized}.0"
        return f"float16({normalized})" if set(suffix) & set("hH") else normalized

    def normalize_hex_float_literal(self, body):
        try:
            normalized = format(Decimal.from_float(float.fromhex(body)), "f")
        except (InvalidOperation, OverflowError, ValueError):
            return body
        if "." not in normalized:
            normalized = f"{normalized}.0"
        return normalized

    def normalize_integer_suffix(self, body, suffix):
        if not suffix:
            return body
        # ``l`` and ``ll`` both make a 64-bit integer.
        suffix = suffix.lower()
        return f"{body}{'u' if 'u' in suffix else ''}{'l' if 'l' in suffix else ''}"

    def map_type(self, slang_type):
        """Map a Slang type name to the closest CrossGL type name."""
        if slang_type:
            slang_type = slang_type.strip()
            element = pointee(slang_type)
            if element is not None:
                return pointer_to(self.map_type(element))
            differential_type = self.map_associated_differential_type(slang_type)
            if differential_type:
                return differential_type
            matrix_type = self.map_slang_matrix_type(slang_type)
            if matrix_type:
                return matrix_type
            if not slang_type.startswith("vector<"):
                slang_type = sized_vector_names(slang_type)
            generic_vector_or_matrix = self.map_generic_vector_or_matrix_type(
                slang_type
            )
            if generic_vector_or_matrix:
                return generic_vector_or_matrix
            self._check_unresolvable_generic_vector_or_matrix(slang_type)
            base_type = slang_type.split("<", 1)[0].strip()
            refuse_unwritable(base_type)
            pointer_buffer_type = self.map_pointer_element_buffer_type(
                slang_type, base_type
            )
            if pointer_buffer_type:
                return pointer_buffer_type
            packed_buffer_type = self.map_packed_element_buffer_type(
                slang_type, base_type
            )
            if packed_buffer_type:
                return packed_buffer_type
            storage_image_type = self.map_integer_storage_image_type(
                slang_type, base_type
            )
            if storage_image_type:
                return storage_image_type
            texture_type = subpass_input_type(slang_type) or sampled_texture_type(
                self, slang_type, base_type
            )
            if texture_type:
                return texture_type
            mapped_type = self.type_map.get(
                slang_type, self.type_map.get(base_type, slang_type)
            )
            mapped_type = self.sanitize_generic_type_expression_arguments(mapped_type)
            mapped_type = self.rename_struct_types(mapped_type)
            mapped_type = self.map_matrix_elements(mapped_type)
            return mapped_type
        return slang_type

    def sanitize_generic_type_expression_arguments(self, type_name):
        text = str(type_name)
        if "<" not in text:
            return type_name

        start = text.find("<")
        if start < 0 or not text.endswith(">"):
            return re.sub(r"!(?=[A-Za-z_])", "not_", text)

        arguments = self.generic_type_arguments(text)
        if not arguments:
            return re.sub(r"!(?=[A-Za-z_])", "not_", text)

        base_type = text[:start]
        sanitized_arguments = [
            self.sanitize_generic_type_argument(argument) for argument in arguments
        ]
        return f"{base_type}<{', '.join(sanitized_arguments)}>"

    def sanitize_generic_type_argument(self, argument):
        argument = re.sub(r"!(?=[A-Za-z_])", "not_", str(argument).strip())
        if "<" in argument:
            argument = self.sanitize_generic_type_expression_arguments(argument)
        if not self.requires_generic_value_argument_encoding(argument):
            return argument
        return self.encode_generic_value_argument(argument)

    def requires_generic_value_argument_encoding(self, argument):
        return re.search(r"[()+\-*/%]", str(argument)) is not None

    def encode_generic_value_argument(self, argument):
        text = str(argument).strip()
        replacements = [
            ("&&", "_and_"),
            ("||", "_or_"),
            ("!=", "_ne_"),
            ("==", "_eq_"),
            ("<=", "_le_"),
            (">=", "_ge_"),
            ("::", "_"),
            ("+", "_plus_"),
            ("-", "_minus_"),
            ("*", "_mul_"),
            ("/", "_div_"),
            ("%", "_mod_"),
            ("<", "_lt_"),
            (">", "_gt_"),
            ("!", "not_"),
        ]
        for old, new in replacements:
            text = text.replace(old, new)
        text = re.sub(r"[^A-Za-z0-9_]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_")
        if not text or not re.match(r"[A-Za-z_]", text):
            text = f"value_{text}" if text else "value"
        elif not text.startswith("value_"):
            text = f"value_{text}"
        return text

    def map_integer_storage_image_type(self, slang_type, base_type):
        """``uimage2D`` or ``iimage2D`` for a storage texture of integer texels."""
        if base_type not in self.STORAGE_IMAGE_RESOURCE_TYPES:
            return None
        image_type = self.type_map.get(base_type)
        element = " ".join(str(storage_image_element_type(slang_type) or "").split())
        wide = wide_image_type(image_type, element)
        if wide is not None:
            return wide
        match = re.fullmatch(
            r"(uint|dword|int)[1-4]?|vector\s*<\s*(uint|dword|int)\s*,\s*[1-4]\s*>",
            element,
        )
        if not image_type or match is None:
            return None
        scalar = match.group(1) or match.group(2)
        return f"{'i' if scalar == 'int' else 'u'}{image_type}"

    # Typed storage textures whose format the bound view decides, as the HLSL
    # importer reads them.
    RUNTIME_FORMAT_STORAGE_TEXTURES = frozenset(
        {
            "RWBuffer",
            "RWTexture1D",
            "RWTexture1DArray",
            "RWTexture2D",
            "RWTexture2DArray",
            "RWTexture2DMS",
            "RWTexture2DMSArray",
            "RWTexture3D",
        }
    )

    def storage_image_format_metadata(self, node):
        """CrossGL ``@format`` (and ``@texel``) of a typed storage texture.

        Slang's ``[format(F)]`` and ``[[vk::image_format(F)]]`` name the format.
        Without them slangc infers one from most element types
        (``slang_image_format_inference``); otherwise, and for an explicit
        ``unknown``, the view bound at run time decides it, so the declaration
        carries ``@format(unknown)`` and ``@texel(...)`` keeps an element type
        other than a four-component one, as the HLSL importer writes them.
        """
        vtype = str(getattr(node, "vtype", "") or "")
        if vtype.split("<", 1)[0].strip() not in self.RUNTIME_FORMAT_STORAGE_TEXTURES:
            return []
        named = False
        for attribute in getattr(node, "attributes", None) or []:
            name = str(attribute.get("name", "")).lower()
            if name not in IMAGE_FORMAT_ATTRIBUTES:
                continue
            named = True
            arguments = attribute.get("arguments", []) or []
            spelled = str(arguments[0]) if arguments else ""
            image_format = crossgl_image_format(spelled) if arguments else None
            if image_format is None:
                raise SlangImportRefused(
                    [
                        f"Slang [{name}({spelled})] on '{node.name}': CrossGL has "
                        "no such storage image format"
                    ]
                )
            if image_format != "unknown":
                return [f"@format({image_format})"]
            break
        wide = wide_element_kind(storage_image_element_type(vtype))
        if wide is not None:
            return [f"@format({WIDE_IMAGE_FORMATS[wide]})"]
        if not named:
            inferred = slang_inferred_image_format(storage_image_element_type(vtype))
            if inferred is not None:
                if crossgl_image_format(inferred) is None:
                    raise SlangImportRefused(
                        [
                            f"Slang storage texture '{node.name}' of type '{vtype}': slangc "
                            f"gives it format {inferred}, and CrossGL has no such storage "
                            "image format"
                        ]
                    )
                return [f"@format({inferred})"]
        metadata = ["@format(unknown)"]
        texel = texel_attribute_arguments(storage_image_element_type(vtype))
        if texel is not None:
            metadata.append(f"@texel({texel})")
        return metadata

    def map_pointer_element_buffer_type(self, slang_type, base_type):
        if base_type not in {"StructuredBuffer", "RWStructuredBuffer"}:
            return None
        args = self.generic_type_arguments(slang_type)
        if len(args) != 1 or "*" not in args[0]:
            return None
        raise SlangImportRefused(
            [
                f"{base_type}<{args[0].strip()}> holds pointers; CrossGL has no "
                "storage buffer whose elements are pointers"
            ]
        )

    def map_packed_element_buffer_type(self, slang_type, base_type):
        # int8_t4_packed and uint8_t4_packed are uint aliases, so a structured
        # buffer of them is a structured buffer of uint, as in the HLSL importer.
        if base_type not in {"StructuredBuffer", "RWStructuredBuffer"}:
            return None
        args = self.generic_type_arguments(slang_type)
        if len(args) != 1 or args[0].strip() not in {
            "int8_t4_packed",
            "uint8_t4_packed",
        }:
            return None
        return f"{base_type}<uint>"

    def map_associated_differential_type(self, slang_type):
        match = self.ASSOCIATED_DIFFERENTIAL_TYPE.fullmatch(str(slang_type))
        if not match:
            return None
        base_type = match.group("base")
        if base_type not in self.type_map and base_type != "half":
            return None
        return self.map_type(base_type)

    _BUILTIN_SCALAR_TYPES = frozenset(
        {
            "bool",
            "int",
            "uint",
            "dword",
            "float",
            "half",
            "double",
            "fixed",
            "min16float",
            "min10float",
            "min16int",
            "min12int",
            "min16uint",
            "float16_t",
            "float32_t",
            "float64_t",
            "int8_t",
            "int16_t",
            "int32_t",
            "int64_t",
            "uint8_t",
            "uint16_t",
            "uint32_t",
            "uint64_t",
        }
    )

    def resolve_type_alias(self, type_name):
        """Follow ``self.source_type_aliases`` from ``type_name`` with cycle detection."""
        name = str(type_name or "").strip()
        aliases = getattr(self, "source_type_aliases", None) or {}
        seen = set()
        while name in aliases and name not in seen:
            seen.add(name)
            name = str(aliases[name] or "").strip()
        return name

    def collect_generic_type_parameter_names(self, ast):
        """Collect generic type parameter names declared on functions, structs, and extensions."""
        names = set()
        nodes = [
            *(getattr(ast, "functions", []) or []),
            *(getattr(ast, "structs", []) or []),
            *(getattr(ast, "extensions", []) or []),
        ]
        for struct in list(getattr(ast, "structs", []) or []) + list(
            getattr(ast, "extensions", []) or []
        ):
            nodes.extend(getattr(struct, "methods", []) or [])
        for node in nodes:
            generic_parameters = getattr(node, "generic_parameters", None)
            if not generic_parameters:
                continue
            for parameter in self.generic_type_arguments(f"_{generic_parameters}"):
                text = parameter.strip()
                words = text.split(None, 1)
                if not words or words[0] in {"let", "each"}:
                    continue
                name = text.partition("=")[0].partition(":")[0].strip()
                if len(name.split()) == 1 and re.fullmatch(r"[A-Za-z_]\w*", name):
                    names.add(name)
        return frozenset(names)

    def _check_unresolvable_generic_vector_or_matrix(self, slang_type):
        """Refuse ``vector<T, N>`` / ``matrix<T, R, C>`` with 1..4 dims and an unknown non-generic scalar."""
        text = str(slang_type or "").strip()
        if "<" not in text or not text.endswith(">"):
            return
        base_type = text.split("<", 1)[0].strip()
        if base_type not in {"vector", "matrix"}:
            return
        args = self.generic_type_arguments(text)
        dims = args[1:2] if base_type == "vector" else args[1:3]
        if any(d.strip().isdigit() and not 1 <= int(d) <= 4 for d in dims):
            raise SlangImportRefused(
                [f"Slang type {text}: vectors and matrices have 1 to 4 components"]
            )
        expected = 2 if base_type == "vector" else 3
        if len(args) != expected or any(
            d.strip() not in {"1", "2", "3", "4"} for d in dims
        ):
            return
        scalar = self.resolve_type_alias(args[0])
        if not re.fullmatch(r"[A-Za-z_]\w*", scalar):
            return
        if scalar in getattr(self, "program_generic_type_names", ()):
            return
        if scalar in self._BUILTIN_SCALAR_TYPES:
            return
        raise SlangImportRefused([f"Slang type {text} has no CrossGL {base_type} type"])

    def map_generic_vector_or_matrix_type(self, slang_type):
        base_type = str(slang_type).split("<", 1)[0].strip()
        if base_type == "vector":
            return self.map_generic_vector_type(slang_type)
        if base_type == "matrix":
            return self.map_generic_matrix_type(slang_type)
        return None

    def crossgl_intrinsic_name(self, name, arguments=()):
        """The CrossGL name of callee ``name``: the CrossGL spelling of a Slang intrinsic ``function_map`` renames.

        Any other callee is carried as written: a constructor, or a Slang or HLSL built-in that CrossGL spells the
        same way. The IR accepts HLSL built-ins as plain calls for the generators to map or refuse, and
        ``declared_functions`` refuses any other name (``builtin_function_names``).
        """
        if name in self.function_map:
            return self.function_map[name]
        if name in SLANG_CORE_FUNCTION_IMPORTS:
            return SLANG_CORE_FUNCTION_IMPORTS[name]
        if name == "abort":
            check_abort_arguments(self.target, arguments)
        refuse_unwritable(name)
        return name

    def map_generic_vector_type(self, slang_type):
        args = self.generic_type_arguments(slang_type)
        if len(args) != 2:
            return None

        scalar_type = self.resolve_type_alias(args[0])
        vector_size = args[1].strip()
        if vector_size not in {"1", "2", "3", "4"}:
            return None

        if vector_size == "1":
            # CrossGL has no one-component vector; ``vector<T, 1>`` holds one ``T``.
            return self.map_type(scalar_type)

        vector_prefixes = {
            "float": "vec",
            "half": "half",
            "int": "ivec",
            "uint": "uvec",
            "bool": "bvec",
            "double": "dvec",
            "int8_t": "i8vec",
            "uint8_t": "u8vec",
            "int16_t": "i16vec",
            "uint16_t": "u16vec",
            "float16_t": "half",
            "int64_t": "i64vec",
            "uint64_t": "u64vec",
            "float64_t": "dvec",
            "int32_t": "ivec",
            "uint32_t": "uvec",
            "float32_t": "vec",
        }
        prefix = vector_prefixes.get(scalar_type)
        if prefix is None:
            if scalar_type in getattr(self, "program_generic_type_names", ()):
                return f"vec{vector_size}<{scalar_type}>"
            return None
        return f"{prefix}{vector_size}"

    def map_generic_matrix_type(self, slang_type):
        matrix_type = self.map_slang_matrix_type(slang_type)
        if matrix_type:
            return matrix_type
        args = self.generic_type_arguments(slang_type)
        if len(args) != 3:
            return None

        scalar_type = self.resolve_type_alias(args[0])
        rows = args[1].strip()
        columns = args[2].strip()
        if rows not in {"1", "2", "3", "4"} or columns not in {"1", "2", "3", "4"}:
            return None
        if rows != columns:
            return None

        matrix_prefixes = {
            "float": "mat",
            "double": "dmat",
        }
        prefix = matrix_prefixes.get(scalar_type)
        if prefix is None:
            return None
        return f"{prefix}{rows}"

    def map_parameter_type(self, slang_type, function_qualifier=None):
        """Map Slang parameter wrapper types to CrossGL value/resource types."""
        patch_element_type = self.non_tessellation_patch_parameter_element_type(
            slang_type, function_qualifier
        )
        if patch_element_type:
            return self.map_type(patch_element_type)
        return self.map_type(self.unwrap_resource_container_type(slang_type))

    def non_tessellation_patch_parameter_array_suffix(
        self, slang_type, function_qualifier
    ):
        patch_type = self.non_tessellation_patch_parameter_type_info(
            slang_type, function_qualifier
        )
        if patch_type is None:
            return ""
        _element_type, control_points = patch_type
        return f"[{control_points}]" if control_points else ""

    def non_tessellation_patch_parameter_element_type(
        self, slang_type, function_qualifier
    ):
        patch_type = self.non_tessellation_patch_parameter_type_info(
            slang_type, function_qualifier
        )
        if patch_type is None:
            return None
        element_type, _control_points = patch_type
        return element_type

    def non_tessellation_patch_parameter_type_info(
        self, slang_type, function_qualifier
    ):
        if function_qualifier in {"tessellation_control", "tessellation_evaluation"}:
            return None
        base_type = str(slang_type or "").split("<", 1)[0].strip()
        if base_type not in {"InputPatch", "OutputPatch"}:
            return None
        arguments = self.generic_type_arguments(slang_type)
        if not arguments:
            return None
        element_type = arguments[0]
        control_points = arguments[1] if len(arguments) > 1 else None
        return element_type, control_points

    def canonical_function_call_name(self, name):
        """Return the CrossGL-facing name for known namespace-qualified builtins."""
        raw_name = str(name)
        base_name = self.method_base_name(raw_name)
        if base_name.startswith(self.HLSL_NAMESPACE_PREFIX):
            unqualified_name = base_name[len(self.HLSL_NAMESPACE_PREFIX) :]
            if self.is_known_hlsl_namespace_builtin(unqualified_name):
                return unqualified_name, True
        return raw_name, False

    def is_known_hlsl_namespace_builtin(self, name):
        return (
            name in self.HLSL_NAMESPACE_SPECIAL_BUILTINS
            or name in self.HLSL_NAMESPACE_BITCAST_BUILTINS
            or name in self.HLSL_NAMESPACE_PASSTHROUGH_BUILTINS
            or name in self.function_map
            or name in self.function_statement_sequences
        )

    def generate_bitcast_intrinsic_call(
        self, function_name, original_args, rendered_args, allow_builtin_lowering
    ):
        if (
            not allow_builtin_lowering
            or function_name not in self.HLSL_NAMESPACE_BITCAST_BUILTINS
            or len(original_args) != 1
        ):
            return None

        source_family = self.numeric_type_family(self.expression_type(original_args[0]))
        if function_name == "asfloat":
            if source_family == "uint":
                return f"uintBitsToFloat({rendered_args[0]})"
            if source_family == "int":
                return f"intBitsToFloat({rendered_args[0]})"
            if source_family == "float":
                return rendered_args[0]
        elif function_name == "asint" and source_family == "float":
            return f"floatBitsToInt({rendered_args[0]})"
        elif function_name == "asuint" and source_family == "float":
            return f"floatBitsToUint({rendered_args[0]})"
        return None

    def collect_sampleable_resource_types(self, ast):
        resources = {}
        for node in getattr(ast, "global_vars", []) or []:
            declaration = node.left if isinstance(node, AssignmentNode) else node
            if self.is_sampleable_resource_type(getattr(declaration, "vtype", None)):
                name = getattr(declaration, "name", None)
                if name is not None:
                    resources[name] = getattr(declaration, "vtype", None)
        return resources

    def collect_storage_image_resource_types(self, ast):
        resources = {}
        for node in getattr(ast, "global_vars", []) or []:
            declaration = node.left if isinstance(node, AssignmentNode) else node
            if self.is_storage_image_resource_type(getattr(declaration, "vtype", None)):
                name = getattr(declaration, "name", None)
                if name is not None:
                    resources[name] = getattr(declaration, "vtype", None)
        return resources

    def collect_global_variable_types(self, ast):
        variables = {}
        for node in getattr(ast, "global_vars", []) or []:
            declaration = node.left if isinstance(node, AssignmentNode) else node
            name = getattr(declaration, "name", None)
            vtype = getattr(declaration, "vtype", None)
            if name is not None and vtype:
                variables[name] = vtype
        for instance in self.glsl_block_instances(ast):
            name = getattr(instance, "name", None)
            vtype = getattr(instance, "vtype", None)
            if name is not None and vtype:
                variables[name] = vtype
        return variables

    def glsl_block_instances(self, ast):
        for block in getattr(ast, "cbuffers", []) or []:
            yield from getattr(block, "instances", []) or []

    def collect_struct_member_types(self, ast, local_structs=None):
        structs = {}
        for struct in getattr(ast, "structs", []) or []:
            self.collect_struct_member_types_from_node(struct, structs)
        for struct in local_structs or []:
            self.collect_struct_member_types_from_node(struct, structs)
        for cbuffer in getattr(ast, "cbuffers", []) or []:
            if isinstance(cbuffer, StructNode):
                self.collect_struct_member_types_from_node(cbuffer, structs)
        for export in getattr(ast, "exports", []) or []:
            item = getattr(export, "item", None)
            if isinstance(item, StructNode):
                self.collect_struct_member_types_from_node(item, structs)
        return structs

    def collect_struct_member_types_from_node(self, struct, structs):
        members = {}
        for member in getattr(struct, "members", []) or []:
            name = getattr(member, "name", None)
            vtype = getattr(member, "vtype", None)
            if name is not None and vtype:
                members[name] = vtype
        if members:
            structs[struct.name] = members

        for nested in getattr(struct, "structs", []) or []:
            self.collect_struct_member_types_from_node(nested, structs)

    def collect_function_local_structs(self, functions):
        structs = []
        seen = set()

        def visit_statement(statement):
            if isinstance(statement, StructNode):
                if getattr(statement, "is_local_declaration", False) or getattr(
                    statement, "is_block_declaration", False
                ):
                    marker = id(statement)
                    if marker not in seen:
                        seen.add(marker)
                        structs.append(statement)
                return
            if isinstance(statement, IfNode):
                visit_statements(statement.if_body)
                visit_statements(statement.else_body or [])
            elif isinstance(statement, ForNode):
                visit_statements(statement.body)
            elif isinstance(statement, WhileNode):
                visit_statements(statement.body)
            elif isinstance(statement, DoWhileNode):
                visit_statements(statement.body)
            elif isinstance(statement, SwitchNode):
                for case in getattr(statement, "ordered_cases", []) or []:
                    visit_statements(case.body)
                visit_statements(getattr(statement, "unlabeled_statements", []) or [])
            elif isinstance(statement, DeferNode):
                visit_statements(statement.body)
            elif isinstance(statement, BlockNode):
                visit_statements(statement.statements)

        def visit_statements(statements):
            if not statements:
                return
            if not isinstance(statements, list):
                statements = [statements]
            for statement in statements:
                visit_statement(statement)

        for function in functions or []:
            visit_statements(getattr(function, "body", []) or [])
        return structs

    def push_variable_type_scope(self, params):
        scope = {}
        for param in params or []:
            name = getattr(param, "name", None)
            vtype = getattr(param, "vtype", None)
            if name is not None and vtype:
                scope[name] = vtype
        self.variable_type_scopes.append(scope)
        self.push_matrix_rank_scope(params)

    def pop_variable_type_scope(self):
        if len(self.variable_type_scopes) > 1:
            self.variable_type_scopes.pop()
        self.pop_matrix_rank_scope()

    def register_variable_type(self, node):
        name = getattr(node, "name", None)
        vtype = getattr(node, "vtype", None)
        if name is not None and vtype:
            self.variable_type_scopes[-1][name] = vtype
            self.record_matrix_rank(node)

    def push_sampleable_resource_scope(self, params):
        scope = set()
        type_scope = {}
        for param in params or []:
            if self.is_sampleable_resource_type(getattr(param, "vtype", None)):
                name = getattr(param, "name", None)
                if name is not None:
                    scope.add(name)
                    type_scope[name] = getattr(param, "vtype", None)
        self.sampleable_resource_scopes.append(scope)
        self.sampleable_resource_type_scopes.append(type_scope)

    def push_storage_image_resource_scope(self, params):
        scope = set()
        type_scope = {}
        for param in params or []:
            if self.is_storage_image_resource_type(getattr(param, "vtype", None)):
                name = getattr(param, "name", None)
                if name is not None:
                    scope.add(name)
                    type_scope[name] = getattr(param, "vtype", None)
        self.storage_image_resource_scopes.append(scope)
        self.storage_image_resource_type_scopes.append(type_scope)

    def pop_sampleable_resource_scope(self):
        if len(self.sampleable_resource_scopes) > 1:
            self.sampleable_resource_scopes.pop()
        if len(self.sampleable_resource_type_scopes) > 1:
            self.sampleable_resource_type_scopes.pop()

    def pop_storage_image_resource_scope(self):
        if len(self.storage_image_resource_scopes) > 1:
            self.storage_image_resource_scopes.pop()
        if len(self.storage_image_resource_type_scopes) > 1:
            self.storage_image_resource_type_scopes.pop()

    def register_sampleable_resource(self, node):
        if self.is_sampleable_resource_type(getattr(node, "vtype", None)):
            name = getattr(node, "name", None)
            if name is not None:
                self.sampleable_resource_scopes[-1].add(name)
                self.sampleable_resource_type_scopes[-1][name] = getattr(
                    node, "vtype", None
                )

    def register_storage_image_resource(self, node):
        if self.is_storage_image_resource_type(getattr(node, "vtype", None)):
            name = getattr(node, "name", None)
            if name is not None:
                self.storage_image_resource_scopes[-1].add(name)
                self.storage_image_resource_type_scopes[-1][name] = getattr(
                    node, "vtype", None
                )

    def is_sampleable_resource_type(self, type_name):
        if not type_name:
            return False
        base_type = str(type_name).strip().split("<", 1)[0].strip()
        return base_type in self.SAMPLEABLE_RESOURCE_TYPES

    def is_storage_image_resource_type(self, type_name):
        if not type_name:
            return False
        base_type = str(type_name).strip().split("<", 1)[0].strip()
        return base_type in self.STORAGE_IMAGE_RESOURCE_TYPES

    def is_buffer_resource_type(self, type_name):
        if not type_name:
            return False
        base_type = str(type_name).strip().split("<", 1)[0].strip()
        return base_type in self.BUFFER_RESOURCE_TYPES

    def expression_type(self, expr):
        if isinstance(expr, VariableNode):
            if expr.vtype:
                return expr.vtype
            declared = self.lookup_variable_type(expr.name)
            if declared is None:
                member = self.matrix_cbuffer_member_types.get(expr.name)
                return member[0] if member is not None else None
            return declared
        if isinstance(expr, ArrayAccessNode):
            return self.expression_type(expr.array)
        if isinstance(expr, MemberAccessNode):
            qualified_name = self.member_access_qualified_name(expr)
            if qualified_name:
                qualified_type = self.lookup_variable_type(qualified_name)
                if qualified_type:
                    return qualified_type
            object_type = self.expression_type(expr.object)
            struct_type = self.unwrap_resource_container_type(object_type)
            if not struct_type:
                return None
            members = self.struct_member_types.get(struct_type)
            if members is not None:
                member_type = members.get(expr.member)
                if member_type:
                    return member_type
            return self.vector_swizzle_type(object_type, expr.member)
        if isinstance(expr, (CastNode, FunctionCallNode, VectorConstructorNode)):
            return self.returned_resource_type(expr)
        return None

    def returned_resource_type(self, expr):
        """The type of the resource that a cast or a function of the program gives, or ``None``."""
        if isinstance(expr, CastNode):
            returned = expr.target_type
        elif isinstance(expr, VectorConstructorNode):
            returned = expr.type_name
        else:
            returned = self.function_return_types.get(str(expr.name))
        known = self.is_sampleable_resource_type(
            returned
        ) or self.is_buffer_resource_type(returned)
        known = known or self.is_storage_image_resource_type(returned)
        return returned if known else None

    def vector_swizzle_type(self, type_name, swizzle):
        scalar_type = self.vector_scalar_type(type_name)
        if scalar_type is None:
            return None
        if not re.fullmatch(r"[xyzwrgba]{1,4}", str(swizzle)):
            return None
        if len(swizzle) == 1:
            return scalar_type
        return f"{scalar_type}{len(swizzle)}"

    def vector_scalar_type(self, type_name):
        if not type_name:
            return None

        generic_type = self.map_generic_vector_type(type_name)
        if generic_type:
            return self.vector_scalar_type(generic_type)

        base_type = self.resource_type_base(type_name)
        match = re.fullmatch(r"(float|half|double|int|uint|bool)([1-4])", base_type)
        if match:
            return match.group(1)

        crossgl_vectors = {
            "vec": "float",
            "dvec": "double",
            "ivec": "int",
            "uvec": "uint",
            "bvec": "bool",
        }
        for prefix, scalar_type in crossgl_vectors.items():
            if re.fullmatch(rf"{prefix}[2-4]", base_type):
                return scalar_type
        return None

    def numeric_type_family(self, type_name):
        if not type_name:
            return None
        scalar_type = self.vector_scalar_type(type_name)
        base_type = scalar_type or self.resource_type_base(type_name)
        if base_type.startswith(("uint", "uvec")):
            return "uint"
        if base_type.startswith(("int", "ivec")):
            return "int"
        if base_type.startswith(("float", "vec")):
            return "float"
        return None

    def lookup_variable_type(self, name):
        if not name:
            return None
        base_name = str(name).split("[", 1)[0]
        for scope in reversed(self.variable_type_scopes):
            if base_name in scope:
                return scope[base_name]
        return None

    def member_access_qualified_name(self, expr):
        if isinstance(expr, VariableNode) and not expr.vtype:
            return expr.name
        if isinstance(expr, MemberAccessNode):
            prefix = self.member_access_qualified_name(expr.object)
            if prefix:
                return f"{prefix}.{expr.member}"
        return None

    def unwrap_resource_container_type(self, type_name):
        if not type_name:
            return None
        type_name = str(type_name).strip()
        while True:
            base_type = type_name.split("<", 1)[0].strip()
            if base_type not in {"ParameterBlock", "ConstantBuffer"}:
                return type_name
            inner_types = self.generic_type_arguments(type_name)
            if not inner_types:
                return type_name
            type_name = inner_types[0]

    def generic_type_arguments(self, type_name):
        text = str(type_name).strip()
        start = text.find("<")
        if start < 0 or not text.endswith(">"):
            return []
        return self.split_top_level_commas(text[start + 1 : -1])

    def generate_storage_image_method_call(self, expr, obj, is_main=False):
        if not self.is_storage_image_resource_expression(expr.object):
            return subpass_load_call(self, expr, obj, is_main)

        resource_type = self.storage_image_resource_expression_type(expr.object)
        resource_base = self.resource_type_base(resource_type)
        args = [self.generate_expression(arg, is_main) for arg in expr.args or []]
        shape = texel_element_shape(storage_image_element_type(resource_type))
        if shape is None:
            raise SlangImportRefused(
                [
                    f"Slang {obj}.{expr.method}: CrossGL images have no texels of "
                    f"type '{resource_type}'"
                ]
            )
        if expr.method == "Load":
            # CrossGL image loads return four components; Load returns the element type.
            narrowing = {1: ".x", 2: ".xy", 3: ".xyz", 4: ""}[shape[1]]
            return f"imageLoad({', '.join([obj] + args)}){narrowing}"
        if (
            expr.method == "Store"
            and len(args) == 2
            and not self.is_multisample_resource_base(resource_base)
        ):
            value = self.widen_storage_image_texel(
                resource_type, self.storage_image_value_shape(expr.args[1]), args[1]
            )
            return f"imageStore({obj}, {args[0]}, {value})"
        return None

    def generate_byte_address_buffer_method_call(self, expr, obj, is_main=False):
        method = self.method_base_name(expr.method)
        helper = self.BYTE_ADDRESS_BUFFER_METHOD_MAP.get(method)
        if helper is None:
            return None

        resource_type = self.buffer_resource_expression_type(expr.object)
        if (
            self.resource_type_base(resource_type)
            not in self.BYTE_ADDRESS_BUFFER_RESOURCE_TYPES
        ):
            return None

        args = [self.generate_expression(arg, is_main) for arg in expr.args or []]
        if method.startswith("Load") and len(args) != 1:
            return None
        if method.startswith("Store") and len(args) != 2:
            return None
        return f"{helper}({', '.join([obj] + args)})"

    def generate_structured_buffer_method_call(self, expr, obj, is_main=False):
        method = self.method_base_name(expr.method)
        resource_type = self.buffer_resource_expression_type(expr.object)
        counted = COUNTED_BUFFER_METHODS.get(
            (self.resource_type_base(self.expression_type(expr.object)), method)
        )
        if counted is not None:
            args = [self.generate_expression(arg, is_main) for arg in expr.args or []]
            return f"{counted}({', '.join([obj, *args])})"
        if method != "Load":
            return None
        if self.resource_type_base(resource_type) not in {
            "StructuredBuffer",
            "RWStructuredBuffer",
        }:
            return None
        if len(expr.args or []) != 1:
            return None
        index = self.generate_expression(expr.args[0], is_main)
        return f"{obj}[{index}]"

    def generate_resource_get_dimensions_statement(self, stmt, indent=0, is_main=False):
        if not isinstance(stmt, MethodCallNode):
            return None
        if self.method_base_name(stmt.method) != "GetDimensions":
            return None

        resource_type = self.sampleable_resource_expression_type(stmt.object)
        storage_image = False
        if resource_type is None:
            resource_type = self.storage_image_resource_expression_type(stmt.object)
            storage_image = resource_type is not None
        if resource_type is None:
            if self.is_buffer_resource_expression(stmt.object):
                return self.generate_buffer_get_dimensions_statement(
                    stmt, indent, is_main
                )
            return None

        resource_base = self.resource_type_base(resource_type)
        if not resource_base:
            return None

        obj = self.generate_expression(stmt.object, is_main)
        rendered_args = [
            self.generate_expression(arg, is_main) for arg in stmt.args or []
        ]
        layout = self.get_dimensions_layout(
            resource_base, obj, rendered_args, storage_image
        )
        if layout is None:
            return None

        indent_text = "    " * indent
        lines = []
        temp_type = self.get_dimensions_size_temp_type(layout["dimensions"])
        temp_name = self.next_generated_temp_name("cgl_getDimensionsSize", temp_type)
        lines.append(
            f"{indent_text}{self.map_type(temp_type)} {temp_name} = "
            f"{layout['size_expr']};\n"
        )

        for target, suffix, arg_index in zip(
            layout["dimension_targets"],
            self.dimension_component_suffixes(layout["dimensions"]),
            layout["dimension_indices"],
        ):
            value = self.cast_get_dimensions_value(
                f"{temp_name}{suffix}", stmt.args[arg_index]
            )
            lines.append(f"{indent_text}{target} = {value};\n")

        if layout.get("levels_target") is not None:
            value = self.cast_get_dimensions_value(
                f"textureQueryLevels({obj})", stmt.args[layout["levels_index"]]
            )
            lines.append(f"{indent_text}{layout['levels_target']} = {value};\n")

        if layout.get("samples_target") is not None:
            sample_query = "imageSamples" if storage_image else "textureSamples"
            value = self.cast_get_dimensions_value(
                f"{sample_query}({obj})", stmt.args[layout["samples_index"]]
            )
            lines.append(f"{indent_text}{layout['samples_target']} = {value};\n")

        return "".join(lines)

    def generate_buffer_get_dimensions_statement(self, stmt, indent=0, is_main=False):
        rendered_args = [
            self.generate_expression(arg, is_main) for arg in stmt.args or []
        ]
        if not rendered_args:
            return None

        obj = self.generate_expression(stmt.object, is_main)
        indent_text = "    " * indent
        args = ", ".join([obj, *rendered_args])
        return f"{indent_text}buffer_dimensions({args});\n"

    def get_dimensions_layout(self, resource_base, obj, rendered_args, storage_image):
        args_count = len(rendered_args)
        if args_count == 0:
            return None

        dimensions = self.GET_DIMENSIONS_MULTISAMPLE_DIMENSIONS.get(resource_base)
        if dimensions is not None:
            if args_count not in {dimensions, dimensions + 1}:
                return None
            size_function = "imageSize" if storage_image else "textureSize"
            return {
                "dimensions": dimensions,
                "size_expr": f"{size_function}({obj})",
                "dimension_targets": rendered_args[:dimensions],
                "dimension_indices": list(range(dimensions)),
                "samples_target": (
                    rendered_args[dimensions] if args_count == dimensions + 1 else None
                ),
                "samples_index": dimensions if args_count == dimensions + 1 else None,
            }

        if storage_image:
            dimensions = self.GET_DIMENSIONS_IMAGE_DIMENSIONS.get(resource_base)
            if dimensions is None or args_count != dimensions:
                return None
            return {
                "dimensions": dimensions,
                "size_expr": f"imageSize({obj})",
                "dimension_targets": rendered_args,
                "dimension_indices": list(range(dimensions)),
            }

        dimensions = self.GET_DIMENSIONS_TEXTURE_DIMENSIONS.get(resource_base)
        if dimensions is None:
            return None
        if resource_base == "Buffer":
            return {
                "dimensions": 1,
                "size_expr": f"textureSize({obj})",
                "dimension_targets": rendered_args[:1],
                "dimension_indices": [0],
            }

        lod = "0"
        out_start = 0
        levels_index = None
        if args_count == dimensions:
            pass
        elif args_count == dimensions + 1:
            levels_index = dimensions
        elif args_count == dimensions + 2:
            lod = rendered_args[0]
            out_start = 1
            levels_index = dimensions + 1
        else:
            return None

        dimension_targets = rendered_args[out_start : out_start + dimensions]
        if len(dimension_targets) != dimensions:
            return None
        return {
            "dimensions": dimensions,
            "size_expr": f"textureSize({obj}, {lod})",
            "dimension_targets": dimension_targets,
            "dimension_indices": list(range(out_start, out_start + dimensions)),
            "levels_target": (
                rendered_args[levels_index] if levels_index is not None else None
            ),
            "levels_index": levels_index,
        }

    def get_dimensions_size_temp_type(self, dimensions):
        if dimensions == 1:
            return "int"
        return f"int{dimensions}"

    def dimension_component_suffixes(self, dimensions):
        if dimensions == 1:
            return [""]
        return [f".{component}" for component in ("x", "y", "z")[:dimensions]]

    def cast_get_dimensions_value(self, value, target_arg):
        if self.get_dimensions_target_scalar_type(target_arg) == "uint":
            return f"uint({value})"
        return value

    def get_dimensions_target_scalar_type(self, target_arg):
        target_type = self.expression_type(target_arg)
        if not target_type:
            return None
        target_base = self.resource_type_base(target_type)
        if target_base in {"int", "uint"}:
            return target_base
        return None

    def next_generated_temp_name(self, base_name, vtype):
        while True:
            raw_name = f"_{base_name}{self.generated_temp_index}"
            self.generated_temp_index += 1
            safe_name = self.sanitize_crossgl_identifier(
                raw_name, self.identifier_used_name_scopes[-1]
            )
            if safe_name not in self.identifier_used_name_scopes[-1]:
                self.identifier_rename_scopes[-1][raw_name] = safe_name
                self.identifier_used_name_scopes[-1].add(safe_name)
                self.variable_type_scopes[-1][raw_name] = vtype
                return safe_name

    def generate_texture_method_call(self, expr, obj, is_main=False):
        if (
            expr.method not in self.SAMPLE_METHOD_MAP
            and expr.method not in self.GATHER_METHOD_COMPONENTS
            and expr.method not in self.GATHER_COMPARE_METHODS
            and expr.method not in self.LOD_QUERY_METHOD_COMPONENTS
        ):
            return None
        if not self.is_sampleable_resource_expression(expr.object):
            return None

        if expr.method in self.LOD_QUERY_METHOD_COMPONENTS:
            return self.generate_texture_lod_query_method_call(expr, obj, is_main)

        resource_type = self.sampleable_resource_expression_type(expr.object)
        residency = status_read(self, expr, resource_type, is_main)
        if residency is not None:
            return residency
        gathers = self.crossgl_offset_gathers(expr, obj, is_main)
        if gathers is not None:
            return gathers

        call_parts = self.crossgl_texture_call_parts(expr, is_main)
        if call_parts is None:
            return None
        texture_func, args = call_parts
        text = f"{texture_func}({', '.join([obj] + args)})"
        return narrowed_texel(self, resource_type, texture_func, text)

    def generate_texture_lod_query_method_call(self, expr, obj, is_main=False):
        component = self.LOD_QUERY_METHOD_COMPONENTS.get(expr.method)
        if component is None:
            return None

        prefix, coord, extra_args = self.split_texture_sample_args(expr, is_main)
        if coord is None or extra_args:
            return None

        args = [obj, *prefix, coord]
        return f"textureQueryLod({', '.join(args)}).{component}"

    def crossgl_texture_call_parts(self, expr, is_main=False):
        if expr.method == "Load":
            resource_type = self.sampleable_resource_expression_type(expr.object)
            args = self.format_texture_load_args(
                expr.args,
                is_main,
                resource_type,
            )
            resource_base = self.resource_type_base(resource_type)
            if self.is_multisample_resource_base(resource_base):
                texture_func = (
                    "texelFetchOffset" if len(expr.args or []) > 2 else "texelFetch"
                )
            else:
                texture_func = (
                    "texelFetchOffset" if len(expr.args or []) > 1 else "texelFetch"
                )
            return texture_func, args

        if expr.method in self.GATHER_METHOD_COMPONENTS:
            return self.crossgl_texture_gather_call_parts(expr, is_main)

        if expr.method in self.GATHER_COMPARE_METHODS:
            return self.crossgl_texture_gather_compare_call_parts(expr, is_main)

        prefix, coord, extra_args = self.split_texture_sample_args(expr, is_main)
        if coord is None:
            return self.SAMPLE_METHOD_MAP[expr.method], prefix + extra_args

        clamped = clamped_sample_parts(expr.method, prefix, coord, extra_args)
        if clamped is not None:
            return clamped

        if expr.method == "Sample":
            if extra_args:
                return "textureOffset", prefix + [coord, *extra_args]
            return "texture", prefix + [coord]

        if expr.method == "SampleBias":
            if len(extra_args) > 1:
                bias, offset, *rest = extra_args
                return "textureOffset", prefix + [coord, offset, bias, *rest]
            return "texture", prefix + [coord, *extra_args]

        if expr.method in {"SampleLevel", "SampleLOD"}:
            if len(extra_args) > 1:
                lod, offset, *rest = extra_args
                return "textureLodOffset", prefix + [coord, lod, offset, *rest]
            return "textureLod", prefix + [coord, *extra_args]

        if expr.method == "SampleGrad":
            return self.crossgl_texture_gradient_call_parts(
                expr, prefix, coord, extra_args
            )

        if expr.method == "SampleCmp":
            if len(extra_args) > 1:
                compare, offset, *rest = extra_args
                return "textureCompareOffset", prefix + [coord, compare, offset, *rest]
            return "textureCompare", prefix + [coord, *extra_args]

        if expr.method == "SampleCmpBias":
            return self.crossgl_texture_compare_bias_call_parts(
                expr, prefix, coord, extra_args
            )

        if expr.method == "SampleCmpLevel":
            if len(extra_args) > 2:
                compare, lod, offset, *rest = extra_args
                return (
                    "textureCompareLodOffset",
                    prefix + [coord, compare, lod, offset, *rest],
                )
            return "textureCompareLod", prefix + [coord, *extra_args]

        if expr.method == "SampleCmpLevelZero":
            if len(extra_args) > 1:
                compare, offset, *rest = extra_args
                return (
                    "textureCompareLodOffset",
                    prefix + [coord, compare, "0.0", offset, *rest],
                )
            return "textureCompareLod", prefix + [coord, *extra_args, "0.0"]

        if expr.method == "SampleCmpGrad":
            if len(extra_args) > 3:
                compare, ddx, ddy, offset, *rest = extra_args
                if rest:
                    self.refuse_texture_overload_extras(
                        "SampleCmpGrad",
                        self.texture_gradient_extra_parameters(
                            rest, includes_lod_clamp=False
                        ),
                    )
                return (
                    "textureCompareGradOffset",
                    prefix + [coord, compare, ddx, ddy, offset],
                )
            return "textureCompareGrad", prefix + [coord, *extra_args]

        return self.SAMPLE_METHOD_MAP[expr.method], prefix + [coord, *extra_args]

    def crossgl_texture_gradient_call_parts(self, expr, prefix, coord, extra_args):
        """``SampleGrad(s, location, ddx, ddy[, offset][, lodClamp][, out status])`` as a CrossGL texture call.

        A cube texture takes no offset. CrossGL carries the minimum-LOD clamp as ``textureGradClamp`` and
        ``textureGradOffsetClamp``; a status output, which reports tile residency, is refused.
        """
        if len(extra_args) <= 2:
            return "textureGrad", prefix + [coord, *extra_args]
        resource_base = self.resource_type_base(
            self.sampleable_resource_expression_type(expr.object)
        )
        if resource_base in self.CUBE_TEXTURE_RESOURCE_BASES:
            ddx, ddy, *rest = extra_args
            if len(rest) == 1:
                return "textureGradClamp", prefix + [coord, ddx, ddy, rest[0]]
        else:
            ddx, ddy, offset, *rest = extra_args
            if not rest:
                return "textureGradOffset", prefix + [coord, ddx, ddy, offset]
            if len(rest) == 1:
                return (
                    "textureGradOffsetClamp",
                    prefix + [coord, ddx, ddy, offset, rest[0]],
                )
        dropped_parameters = ["status output"]
        if len(rest) > 2:
            dropped_parameters.append("extra arguments")
        self.refuse_texture_overload_extras("SampleGrad", dropped_parameters)

    def crossgl_texture_compare_bias_call_parts(self, expr, prefix, coord, extra_args):
        if len(extra_args) < 2:
            return "textureCompare", prefix + [coord, *extra_args]

        # SampleCmpBias(s, location, compare, bias[, offset][, clamp][, status]): CrossGL's textureCompare has no
        # bias operand, so every call with a bias is refused, naming each operand that would be lost.
        resource_base = self.resource_type_base(
            self.sampleable_resource_expression_type(expr.object)
        )
        has_offset = (
            len(extra_args) > 2
            and resource_base not in self.CUBE_TEXTURE_RESOURCE_BASES
        )
        trailing_args = extra_args[3:] if has_offset else extra_args[2:]
        dropped_parameters = ["LOD bias"]
        if trailing_args:
            dropped_parameters.append("LOD clamp")
        if len(trailing_args) > 1:
            dropped_parameters.append("status output")
        if len(trailing_args) > 2:
            dropped_parameters.append("extra arguments")
        self.refuse_texture_overload_extras("SampleCmpBias", dropped_parameters)

    def refuse_texture_overload_extras(self, member, dropped_parameters):
        """Refuse a texture method call whose trailing operands CrossGL's texture functions have no place for."""
        parameters = ", ".join(dropped_parameters)
        raise SlangImportRefused(
            [
                f"texture overload extras for {member}: CrossGL has no operand for "
                f"{parameters}"
            ]
        )

    def texture_gradient_extra_parameters(self, trailing_args, includes_lod_clamp=True):
        dropped_parameters = []
        extra_start_index = 2 if includes_lod_clamp else 1
        if includes_lod_clamp and trailing_args:
            dropped_parameters.append("LOD clamp")
        if len(trailing_args) > int(includes_lod_clamp):
            dropped_parameters.append("status output")
        if len(trailing_args) > extra_start_index:
            dropped_parameters.append("extra arguments")
        return dropped_parameters

    def crossgl_texture_gather_call_parts(self, expr, is_main=False):
        prefix, coord, extra_args = self.split_texture_sample_args(expr, is_main)
        if coord is None:
            return "textureGather", prefix + extra_args

        component = self.GATHER_METHOD_COMPONENTS[expr.method]
        args = prefix + [coord]

        if extra_args:
            offset, *rest = extra_args
            args.append(offset)
            if component is not None:
                args.append(component)
            args.extend(rest)
            return "textureGatherOffset", args

        if component is not None:
            args.append(component)
        return "textureGather", args

    def crossgl_offset_gathers(self, expr, obj, is_main=False):
        """A gather with four offsets as the vector of component ``i`` of the gather at offset ``i``, or ``None``.

        That is HLSL's operation, which Slang shares. CrossGL's ``textureGatherOffsets`` is GLSL's: it reads texel
        ``T_i0_j0`` at every offset.
        """
        if expr.method in self.GATHER_COMPARE_METHODS:
            function, component, compared = "textureGatherCompareOffset", None, 1
        elif expr.method in self.GATHER_METHOD_COMPONENTS:
            function, compared = "textureGatherOffset", 0
            component = self.GATHER_METHOD_COMPONENTS[expr.method]
        else:
            return None
        prefix, coord, extra_args = self.split_texture_sample_args(expr, is_main)
        if coord is None or len(extra_args) != compared + 4:
            return None
        operands = [obj, *prefix, coord, *extra_args[:compared]]
        trailing = [] if component is None else [component]
        texture_type = str(self.sampleable_resource_expression_type(expr.object))
        integer = re.search(r"<\s*(?:vector\s*<\s*)?(u?)int", texture_type)
        vector = "" if integer is None else integer.group(1) or "i"
        texels = [
            f"{function}({', '.join([*operands, offset, *trailing])}).{lane}"
            for offset, lane in zip(extra_args[compared:], "xyzw")
        ]
        return f"{vector}vec4({', '.join(texels)})"

    def crossgl_texture_gather_compare_call_parts(self, expr, is_main=False):
        prefix, coord, extra_args = self.split_texture_sample_args(expr, is_main)
        if coord is None or len(extra_args) not in {1, 2}:
            return None

        compare = extra_args[0]
        if len(extra_args) == 2:
            offset = extra_args[1]
            return "textureGatherCompareOffset", prefix + [coord, compare, offset]

        return "textureGatherCompare", prefix + [coord, compare]

    def format_texture_method_args(self, expr, is_main=False):
        if expr.method == "Load":
            return self.format_texture_load_args(
                expr.args,
                is_main,
                self.sampleable_resource_expression_type(expr.object),
            )
        return [self.generate_expression(arg, is_main) for arg in expr.args]

    def split_texture_sample_args(self, expr, is_main=False):
        generated_args = [
            self.generate_expression(arg, is_main) for arg in expr.args or []
        ]
        coord_index = 1 if self.texture_method_uses_explicit_sampler(expr) else 0
        if len(generated_args) <= coord_index:
            return generated_args, None, []
        prefix = generated_args[:coord_index]
        coord = generated_args[coord_index]
        extra_args = generated_args[coord_index + 1 :]
        return prefix, coord, extra_args

    def texture_method_uses_explicit_sampler(self, expr):
        type_name = self.sampleable_resource_expression_type(expr.object)
        if not type_name:
            return False
        base_type = str(type_name).strip().split("<", 1)[0].strip()
        return base_type.startswith("Texture")

    def format_texture_load_args(self, args, is_main=False, resource_type=None):
        if args:
            load_args = self.split_texture_load_vector_argument(
                args[0], is_main, resource_type
            )
            if load_args is not None:
                trailing_args = [
                    self.generate_expression(arg, is_main) for arg in args[1:]
                ]
                return load_args + trailing_args
        return [self.generate_expression(arg, is_main) for arg in args]

    def split_texture_load_vector_argument(
        self, arg, is_main=False, resource_type=None
    ):
        vector_type = None
        vector_args = None

        if isinstance(arg, VectorConstructorNode):
            vector_type = arg.type_name
            vector_args = arg.args
        elif isinstance(arg, FunctionCallNode):
            vector_type = arg.name
            vector_args = arg.args

        base_type = str(resource_type or "").strip().split("<", 1)[0].strip()
        if self.is_multisample_resource_base(base_type):
            return None

        layout = self.texture_load_vector_layout(base_type)
        if layout is None:
            return None

        expected_vector_size, coord_rank = layout
        if vector_type is None:
            vector_type = self.expression_type(arg)

        vector_kind = self.texture_load_vector_kind(vector_type, expected_vector_size)
        if vector_kind is None:
            return load_operands(self, arg, coord_rank, vector_type, is_main)

        if vector_args is None:
            rendered = self.generate_expression(arg, is_main)
            return [
                self.texture_load_swizzle(rendered, coord_rank),
                f"{rendered}.{self.texture_load_mip_component(coord_rank)}",
            ]

        operands = self.split_texture_load_constructor_args(
            vector_kind, vector_args, coord_rank, is_main
        )
        if operands is None:
            return load_operands(self, arg, coord_rank, vector_type, is_main)
        return operands

    def texture_load_vector_layout(self, resource_base):
        return {
            "Texture1D": (2, 1),
            "Sampler1D": (2, 1),
            "Texture1DArray": (3, 2),
            "Sampler1DArray": (3, 2),
            "Texture2D": (3, 2),
            "Sampler2D": (3, 2),
            "Texture2DArray": (4, 3),
            "Sampler2DArray": (4, 3),
            "Texture3D": (4, 3),
            "Sampler3D": (4, 3),
        }.get(resource_base)

    def texture_load_vector_kind(self, vector_type, expected_size):
        if not vector_type:
            return None
        vector_type = str(vector_type).strip()
        if vector_type == f"int{expected_size}":
            return "int"
        if vector_type == f"uint{expected_size}":
            return "uint"
        return None

    def split_texture_load_constructor_args(
        self, vector_kind, vector_args, coord_rank, is_main=False
    ):
        if len(vector_args) == coord_rank + 1:
            components = [
                self.generate_expression(component, is_main)
                for component in vector_args[:coord_rank]
            ]
            mip = self.generate_expression(vector_args[-1], is_main)
            return [
                self.texture_load_coord_from_components(
                    vector_kind, coord_rank, components
                ),
                mip,
            ]

        if len(vector_args) == 2:
            coord_arg = vector_args[0]
            if self.expression_vector_rank(coord_arg) == coord_rank:
                coord = self.generate_expression(coord_arg, is_main)
                if not re.match("u?int", str(self.expression_type(coord_arg) or "int")):
                    coord = f"ivec{coord_rank}({coord})"
                mip = self.generate_expression(vector_args[1], is_main)
                return [coord, mip]

        if len(vector_args) == 3 and coord_rank == 3:
            prefix_arg = vector_args[0]
            if self.expression_vector_rank(prefix_arg) == 2:
                prefix = self.generate_expression(prefix_arg, is_main)
                layer_or_depth = self.generate_expression(vector_args[1], is_main)
                mip = self.generate_expression(vector_args[2], is_main)
                coord = self.texture_load_coord_from_components(
                    vector_kind, coord_rank, [prefix, layer_or_depth]
                )
                return [coord, mip]

        return None

    def texture_load_coord_from_components(self, vector_kind, coord_rank, components):
        if coord_rank == 1:
            return components[0]
        coord_type = f"{'i' if vector_kind == 'int' else 'u'}vec{coord_rank}"
        return f"{coord_type}({', '.join(components)})"

    def expression_vector_rank(self, expr):
        type_name = None
        if isinstance(expr, VectorConstructorNode):
            type_name = expr.type_name
        elif isinstance(expr, FunctionCallNode):
            type_name = expr.name
        else:
            type_name = self.expression_type(expr)
        if not type_name:
            return None
        match = re.fullmatch(r"(?:u?int|float|double|bool)([2-4])", str(type_name))
        if match:
            return int(match.group(1))
        return None

    def texture_load_swizzle(self, value, coord_rank):
        if coord_rank == 1:
            return f"{value}.x"
        return f"{value}.{self.texture_load_components(coord_rank)}"

    def texture_load_mip_component(self, coord_rank):
        return self.texture_load_components(coord_rank + 1)[-1]

    def texture_load_components(self, count):
        return "xyzw"[:count]

    def is_multisample_resource_base(self, resource_base):
        return resource_base in {
            "Texture2DMS",
            "Texture2DMSArray",
            "Sampler2DMS",
            "Sampler2DMSArray",
            "RWTexture2DMS",
            "RWTexture2DMSArray",
        }

    def is_sampleable_resource_expression(self, expr):
        return self.sampleable_resource_expression_type(expr) is not None

    def is_storage_image_resource_expression(self, expr):
        return self.storage_image_resource_expression_type(expr) is not None

    def is_buffer_resource_expression(self, expr):
        return self.buffer_resource_expression_type(expr) is not None

    def storage_image_resource_expression_type(self, expr):
        name = self.expression_base_name(expr)
        if name is not None:
            for scope in reversed(self.storage_image_resource_type_scopes):
                if name in scope:
                    return scope[name]
        type_name = self.expression_type(expr)
        if self.is_storage_image_resource_type(type_name):
            return type_name
        return None

    def sampleable_resource_expression_type(self, expr):
        name = self.expression_base_name(expr)
        if name is not None:
            for scope in reversed(self.sampleable_resource_type_scopes):
                if name in scope:
                    return scope[name]
        type_name = self.expression_type(expr)
        if self.is_sampleable_resource_type(type_name):
            return type_name
        return None

    def buffer_resource_expression_type(self, expr):
        type_name = self.expression_type(expr)
        if self.is_buffer_resource_type(type_name):
            return type_name
        return None

    def resource_type_base(self, type_name):
        if not type_name:
            return None
        return str(type_name).strip().split("<", 1)[0].strip()

    def method_base_name(self, method_name):
        return str(method_name).split("<", 1)[0]

    def expression_base_name(self, expr):
        if isinstance(expr, str):
            return expr.split("[", 1)[0]
        if isinstance(expr, VariableNode):
            return expr.name.split("[", 1)[0]
        if isinstance(expr, ArrayAccessNode):
            return self.expression_base_name(expr.array)
        return None

    def is_fragment_position_input_parameter(
        self, semantic, function_qualifier=None, parameter=None
    ):
        if semantic is None or str(semantic).upper() != "SV_POSITION":
            return False
        if str(function_qualifier or "").lower() not in {"fragment", "pixel"}:
            return False
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(parameter, "qualifiers", []) or []
        }
        return not qualifiers.intersection({"out", "inout"})

    def is_vertex_position_input_parameter(
        self, semantic, function_qualifier=None, parameter=None
    ):
        if not self.is_position_semantic(semantic):
            return False
        if str(function_qualifier or "").lower() != "vertex":
            return False
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(parameter, "qualifiers", []) or []
        }
        return not qualifiers.intersection({"out", "inout"})

    def is_fragment_coverage_input_parameter(
        self, semantic, function_qualifier=None, parameter=None
    ):
        if semantic is None or str(semantic).lower() != "sv_coverage":
            return False
        if str(function_qualifier or "").lower() not in {"fragment", "pixel"}:
            return False
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(parameter, "qualifiers", []) or []
        }
        return not qualifiers.intersection({"out", "inout"})

    def is_no_perspective_barycentric_parameter(self, parameter):
        qualifiers = {
            str(qualifier).strip().lower()
            for qualifier in getattr(parameter, "qualifiers", []) or []
        }
        return any("noperspective" in qualifier for qualifier in qualifiers)

    def map_semantic(self, semantic, function_qualifier=None, parameter=None):
        """Map a Slang semantic to CrossGL semantic annotation syntax."""
        if semantic is None:
            return ""
        ray_payload_access = self.map_ray_payload_access_semantic(semantic)
        if ray_payload_access:
            return ray_payload_access
        if str(semantic).lower() == "sv_barycentrics":
            if self.is_no_perspective_barycentric_parameter(parameter):
                return "@ gl_BaryCoordNoPerspEXT"
            return "@ gl_BaryCoordEXT"
        if self.is_fragment_position_input_parameter(
            semantic, function_qualifier, parameter
        ):
            return "@ gl_FragCoord"
        if self.is_vertex_position_input_parameter(
            semantic, function_qualifier, parameter
        ):
            # An ordinary vertex attribute, under the name it had before
            # SV_Position mapped to gl_Position.
            return f"@ Out_Position{str(semantic)[len('SV_Position'):]}"
        if self.is_fragment_coverage_input_parameter(
            semantic, function_qualifier, parameter
        ):
            return "@ gl_SampleMaskIn"
        mapped_semantic = self.semantic_map.get(semantic)
        if mapped_semantic is None:
            mapped_semantic = self.hlsl_system_semantic_map.get(str(semantic).lower())
        if mapped_semantic is None:
            texcoord_match = re.fullmatch(r"TEXCOORD(\d+)", str(semantic).upper())
            if texcoord_match:
                mapped_semantic = f"TexCoord{texcoord_match.group(1)}"
        if mapped_semantic is None:
            color_match = re.fullmatch(r"COLOR(\d+)", str(semantic).upper())
            if color_match:
                mapped_semantic = f"Color{color_match.group(1)}"
        if mapped_semantic is None:
            target_match = re.fullmatch(r"SV_TARGET(\d*)", str(semantic).upper())
            if target_match:
                target_index = target_match.group(1)
                mapped_semantic = (
                    f"gl_FragData[{int(target_index)}]"
                    if target_index
                    else "gl_FragColor"
                )
        if mapped_semantic is None:
            depth_match = re.fullmatch(
                r"SV_DEPTH(GREATEREQUAL|LESSEQUAL)?", str(semantic).upper()
            )
            if depth_match:
                # SV_DepthGreaterEqual and SV_DepthLessEqual are conservative depth: CrossGL's depth_greater and
                # depth_less on gl_FragDepth, as the HLSL import writes them.
                mapped_semantic = {
                    None: "gl_FragDepth",
                    "GREATEREQUAL": "gl_FragDepth @ depth_greater",
                    "LESSEQUAL": "gl_FragDepth @ depth_less",
                }[depth_match.group(1)]
        if mapped_semantic is None:
            for hlsl_prefix, crossgl_semantic in (
                ("SV_CLIPDISTANCE", "gl_ClipDistance"),
                ("SV_CULLDISTANCE", "gl_CullDistance"),
            ):
                semantic_upper = str(semantic).upper()
                if not semantic_upper.startswith(hlsl_prefix):
                    continue
                suffix = semantic_upper[len(hlsl_prefix) :]
                if not suffix or suffix.isdigit():
                    mapped_semantic = crossgl_semantic
                    break
        if mapped_semantic is None:
            for hlsl_prefix, crossgl_prefix in (
                ("NORMAL", "in_Normal"),
                ("TANGENT", "in_Tangent"),
                ("BINORMAL", "in_Binormal"),
                ("BLENDINDICES", "in_BlendIndices"),
                ("BLENDWEIGHT", "in_BlendWeight"),
            ):
                indexed_match = re.fullmatch(
                    rf"{hlsl_prefix}(\d+)", str(semantic).upper()
                )
                if indexed_match:
                    mapped_semantic = f"{crossgl_prefix}{indexed_match.group(1)}"
                    break
        return f"@ {mapped_semantic or semantic}"

    def map_ray_payload_access_semantic(self, semantic):
        access_parts = self.split_semantic_chain(semantic)
        mapped = []
        for part in access_parts:
            match = self.RAY_PAYLOAD_ACCESS_SEMANTIC.match(part)
            if not match:
                return ""
            access_kind, access_args = match.groups()
            mapped.append(f"@ ray_payload_{access_kind}({access_args})")
        return " ".join(mapped)

    def split_semantic_chain(self, semantic):
        parts = []
        start = 0
        depth = 0
        for index, char in enumerate(semantic):
            if char == "(":
                depth += 1
            elif char == ")":
                depth = max(0, depth - 1)
            elif char == ":" and depth == 0:
                parts.append(semantic[start:index])
                start = index + 1
        parts.append(semantic[start:])
        return parts
