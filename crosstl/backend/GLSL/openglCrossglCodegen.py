"""Reverse code generator that emits CrossGL from GLSL AST nodes."""

import re

from crosstl.glsl_builtins import GLSL_BUILTIN_INT_LIMITS
from crosstl.translator.codegen.image_access_contracts import SUPPORTED_IMAGE_FORMATS
from crosstl.translator.codegen.texture_lod_clamp import (
    TextureLodClampUnsupportedError,
)
from crosstl.translator.integer_literals import crossgl_legacy_octal
from crosstl.translator.parsing.vocabulary import WAVE_INTRINSICS
from crosstl.translator.refusals import OpenGLSourceRefusal
from crosstl.translator.wave_operations import GLSL_SUBGROUP_FUNCTIONS

from ...translator.ray_query_vocabulary import (
    GLSL_HIT_METHODS,
    GLSL_QUERY_METHODS,
    GLSL_SIGNED_INDICES,
)
from ..switch_clauses import ordered_switch_clauses
from ..switch_scope_declarations import share_switch_declarations
from . import atomic_counter_offsets
from .aggregate_equality import constructed_array, lower_aggregate_equality
from .assumption_import import import_assumption
from .block_member_names import (
    function_variable_names,
    instance_block_member_names,
)
from .buffer_reference_blocks import buffer_reference_attributes
from .cooperative_matrix_import import import_cooperative_matrices
from .cooperative_vector_import import import_cooperative_vectors
from .hit_objects import import_hit_object_call
from .import_exact_lookups import crossgl_operator, declared_name, folded_operator
from .import_tables import (
    GLSL_FUNCTION_MAP,
    GLSL_IMAGE_FUNCTION_OPERATIONS,
    GLSL_TEXTURE_FUNCTION_OPERATIONS,
    GLSL_TYPE_MAP,
)
from .narrow_arithmetic import (
    converted_narrow_operands,
    converted_narrow_values,
    import_call_arguments,
    import_narrow_binary,
    import_narrow_unary,
    narrow_store_targets,
)
from .OpenglAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    ContinueNode,
    DiscardNode,
    DoWhileNode,
    ForNode,
    FunctionCallNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    NumberNode,
    PostfixOpNode,
    ReturnNode,
    ShaderNode,
    StructNode,
    SwitchNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
    WhileNode,
)
from .scoped_atomics import import_scoped_atomic_call
from .shader_sections import GLSLShaderSectionMixin
from .shadow_textures import retype_shadow_textures
from .side_effects import has_side_effects
from .sparse_textures import import_sparse_texture_call
from .std140_element_strides import std140_stride_is_std430_stride
from .subgroup_import import ARB_BALLOT_VARIABLES, import_subgroup_call
from .unsupported_types import refuse_unsupported_glsl_types
from .view_index_import import import_view_index

try:
    from crosstl.translator.lexer import KEYWORDS as CROSSGL_KEYWORDS
except ImportError:
    CROSSGL_KEYWORDS = {}

CROSSGL_RESERVED_IDENTIFIERS = set(CROSSGL_KEYWORDS) | {"true", "false"}
ARRAY_VARIABLE_KEY_PREFIX = "[]"
SHORT_INTEGER_LITERAL_SUFFIX_RE = re.compile(
    r"^(?P<body>(?:0[xX][0-9a-fA-F]+|\d+))(?P<suffix>[uU][sS]|[sS])$"
)
LONG_INTEGER_LITERAL_SUFFIX_RE = re.compile(
    r"^(?P<body>(?:0[xX][0-9a-fA-F]+|0[0-7]*|\d+))"
    r"(?P<suffix>[uU][lL]{1,2}|[lL]{1,2}[uU]?)$"
)
DOUBLE_FLOAT_LITERAL_SUFFIX_RE = re.compile(
    r"^(?P<body>"
    r"0[xX](?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?|\.[0-9a-fA-F]+)[pP][+-]?\d+"
    r"|(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?"
    r"|\d+[eE][+-]?\d+"
    r")[lL][fF]$"
)
HALF_FLOAT_LITERAL_SUFFIX_RE = re.compile(
    r"^(?P<body>"
    r"0[xX](?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?|\.[0-9a-fA-F]+)[pP][+-]?\d+"
    r"|(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?"
    r"|\d+[eE][+-]?\d+"
    r")[hH][fF]$"
)


_NV_INTERLOCKS = frozenset({"beginInvocationInterlockNV", "endInvocationInterlockNV"})


class GLSLToCrossGLConverter(GLSLShaderSectionMixin):
    """Serialize OpenGL backend AST nodes back into CrossGL source."""

    BUFFER_BLOCK_LAYOUT_QUALIFIERS = {"std140", "std430", "scalar"}
    RAY_STORAGE_QUALIFIERS = {
        "raypayloadext": "rayPayloadEXT",
        "raypayloadinext": "rayPayloadInEXT",
        "hitattributeext": "hitAttributeEXT",
        "hitobjectattributeext": "hitObjectAttributeEXT",
        "hitobjectattributenv": "hitObjectAttributeEXT",
        "callabledataext": "callableDataEXT",
        "callabledatainext": "callableDataInEXT",
    }
    STORAGE_QUALIFIER_ATTRIBUTES = {
        **RAY_STORAGE_QUALIFIERS,
        "taskpayloadsharedext": "taskPayloadSharedEXT",
        "tileimageext": "tileImageEXT",
    }
    INTERFACE_QUALIFIER_NAMES = {
        "in": "in",
        "out": "out",
        "inout": "inout",
        "patch": "patch",
        "flat": "flat",
        "smooth": "smooth",
        "noperspective": "noperspective",
        "centroid": "centroid",
        "sample": "sample",
        "perprimitive": "perprimitive",
        "perprimitiveext": "perprimitive",
        "perprimitivenv": "perprimitive",
        "pervertex": "pervertex",
        "pervertexext": "pervertex",
        "pervertexnv": "pervertex",
        "perview": "perview",
        "perviewext": "perview",
        "perviewnv": "perview",
    }
    VULKAN_MEMORY_MODEL_QUALIFIER_ATTRIBUTES = {
        "devicecoherent": "devicecoherent",
        "workgroupcoherent": "workgroupcoherent",
        "subgroupcoherent": "subgroupcoherent",
        "queuefamilycoherent": "queuefamilycoherent",
        "shadercallcoherent": "shadercallcoherent",
        "nonprivate": "nonprivate",
        "nontemporal": "nontemporal",
    }
    VARIABLE_QUALIFIER_ATTRIBUTES = {
        "invariant": "invariant",
        "precise": "precise",
        "nonuniformext": "nonuniformEXT",
        "spirv_by_reference": "spirv_by_reference",
        **VULKAN_MEMORY_MODEL_QUALIFIER_ATTRIBUTES,
        "lowp": "lowp",
        "mediump": "mediump",
        "highp": "highp",
    }
    LAYOUT_ATTRIBUTE_NAMES = (
        "constant_id",
        "location",
        "component",
        "index",
        "input_attachment_index",
        "offset",
        "align",
        "stream",
        "xfb_buffer",
        "xfb_offset",
        "xfb_stride",
    )
    BLEND_SUPPORT_LAYOUT_ATTRIBUTE_NAMES = (
        "blend_support_multiply",
        "blend_support_screen",
        "blend_support_overlay",
        "blend_support_darken",
        "blend_support_lighten",
        "blend_support_colordodge",
        "blend_support_colorburn",
        "blend_support_hardlight",
        "blend_support_softlight",
        "blend_support_difference",
        "blend_support_exclusion",
        "blend_support_hsl_hue",
        "blend_support_hsl_saturation",
        "blend_support_hsl_color",
        "blend_support_hsl_luminosity",
        "blend_support_all_equations",
    )
    BARE_LAYOUT_ATTRIBUTE_NAMES = (
        "column_major",
        "depth_any",
        "depth_greater",
        "depth_less",
        "depth_unchanged",
        "origin_upper_left",
        "pixel_center_integer",
        "row_major",
        *BLEND_SUPPORT_LAYOUT_ATTRIBUTE_NAMES,
    )
    NON_STRUCT_STAGE_TYPES = {
        "compute",
        "geometry",
        "tessellation_control",
        "tessellation_evaluation",
        "mesh",
        "task",
        "ray_generation",
        "ray_intersection",
        "ray_any_hit",
        "ray_closest_hit",
        "ray_miss",
        "ray_callable",
    }
    RAY_QUERY_SIMPLE_METHODS = GLSL_QUERY_METHODS
    RAY_QUERY_COMMITTED_METHODS = GLSL_HIT_METHODS
    SHADOW_TEXTURE_COMPARE_FUNCTIONS = {
        "texture": "textureCompare",
        "textureLod": "textureCompareLod",
        "textureLodOffset": "textureCompareLodOffset",
        "textureGrad": "textureCompareGrad",
        "textureGradOffset": "textureCompareGradOffset",
        "textureOffset": "textureCompareOffset",
    }
    SHADOW_TEXTURE_NATIVE_ARG_COUNTS = {
        "texture": 2,
        "textureLod": 3,
        "textureLodOffset": 4,
        "textureGrad": 4,
        "textureGradOffset": 5,
        "textureOffset": 3,
    }
    # GL_ARB_sparse_texture_clamp functions: (CrossGL operation, its depth-compare form, operands between the
    # coordinate and the clamp). The clamp precedes an optional bias, as in CrossGL.
    ARB_LOD_CLAMP_FUNCTIONS = {
        "textureClampARB": ("textureClamp", "textureCompareClamp", 0),
        "textureOffsetClampARB": ("textureOffsetClamp", "textureCompareOffsetClamp", 1),
        "textureGradClampARB": ("textureGradClamp", "textureCompareGradClamp", 2),
        "textureGradOffsetClampARB": (
            "textureGradOffsetClamp",
            "textureCompareGradOffsetClamp",
            3,
        ),
    }
    LEGACY_SHADOW_TEXTURE_COMPARE_FUNCTIONS = {
        "shadow2D": "textureCompare",
        "shadow2DLod": "textureCompareLod",
        "shadow2DRect": "textureCompare",
    }
    TWO_DIMENSIONAL_SHADOW_SAMPLERS = {"sampler2DShadow", "sampler2DRectShadow"}
    SHADOW_PROJECTED_TEXTURE_COMPARE_FUNCTIONS = {
        "textureProj": "textureCompareProj",
        "textureProjOffset": "textureCompareProjOffset",
        "textureProjLod": "textureCompareProjLod",
        "textureProjLodOffset": "textureCompareProjLodOffset",
        "textureProjGrad": "textureCompareProjGrad",
        "textureProjGradOffset": "textureCompareProjGradOffset",
    }
    SHADOW_PROJECTED_TEXTURE_NATIVE_ARG_COUNTS = {
        "textureProj": 2,
        "textureProjOffset": 3,
        "textureProjLod": 3,
        "textureProjLodOffset": 4,
        "textureProjGrad": 4,
        "textureProjGradOffset": 5,
    }
    SHADOW_SAMPLER_PACKED_COORD_SWIZZLES = {
        "sampler1DArrayShadow": ("xy", "z"),
        "sampler2DShadow": ("xy", "z"),
        "sampler2DArrayShadow": ("xyz", "w"),
        "sampler2DRectShadow": ("xy", "z"),
        "samplerCubeShadow": ("xyz", "w"),
    }
    SHADOW_SAMPLER_SEPARATE_COMPARE_TYPES = {"samplerCubeArrayShadow"}
    VERTEX_BUILTIN_OUTPUT_TYPES = {
        "gl_Position": "vec4",
        "gl_PointSize": "float",
        "gl_ClipDistance": "float",
        "gl_CullDistance": "float",
        "gl_Layer": "int",
        "gl_ViewportIndex": "int",
        "gl_PrimitiveShadingRateEXT": "int",
    }
    VERTEX_BUILTIN_ARRAY_OUTPUTS = {"gl_ClipDistance", "gl_CullDistance"}
    BUILTIN_INTERFACE_BLOCK_NAMES = {"gl_PerVertex"}
    DEFAULT_SHADER_TYPE = "vertex"

    def __init__(self, shader_type=None, *, tensor_buffers=False):
        self.tensor_buffers = tensor_buffers
        self.shader_type = shader_type
        self.indent_level = 0
        self.indent_str = "    "

        self.function_map = dict(GLSL_FUNCTION_MAP)
        legacy_texture_aliases = {
            "texture1D": ("texture", "sample"),
            "texture2D": ("texture", "sample"),
            "texture3D": ("texture", "sample"),
            "texture2DRect": ("texture", "sample"),
            "texture2DRectProj": ("textureProj", "sample_projected"),
            "textureCube": ("texture", "sample"),
            "texture1DProj": ("textureProj", "sample_projected"),
            "texture2DProj": ("textureProj", "sample_projected"),
            "texture3DProj": ("textureProj", "sample_projected"),
            "texture1DLod": ("textureLod", "sample_lod"),
            "texture2DLod": ("textureLod", "sample_lod"),
            "texture3DLod": ("textureLod", "sample_lod"),
            "textureCubeLod": ("textureLod", "sample_lod"),
            "texture1DProjLod": ("textureProjLod", "sample_projected"),
            "texture2DProjLod": ("textureProjLod", "sample_projected"),
            "texture3DProjLod": ("textureProjLod", "sample_projected"),
            "texture1DGrad": ("textureGrad", "sample_grad"),
            "texture2DGrad": ("textureGrad", "sample_grad"),
            "texture3DGrad": ("textureGrad", "sample_grad"),
            "textureCubeGrad": ("textureGrad", "sample_grad"),
            "texture1DProjGrad": ("textureProjGrad", "sample_projected"),
            "texture2DProjGrad": ("textureProjGrad", "sample_projected"),
            "texture3DProjGrad": ("textureProjGrad", "sample_projected"),
            "texture1DOffset": ("textureOffset", "sample_offset"),
            "texture2DOffset": ("textureOffset", "sample_offset"),
            "texture3DOffset": ("textureOffset", "sample_offset"),
            "texture1DLodOffset": ("textureLodOffset", "sample_lod"),
            "texture2DLodOffset": ("textureLodOffset", "sample_lod"),
            "texture3DLodOffset": ("textureLodOffset", "sample_lod"),
            "texture1DGradOffset": ("textureGradOffset", "sample_grad"),
            "texture2DGradOffset": ("textureGradOffset", "sample_grad"),
            "texture3DGradOffset": ("textureGradOffset", "sample_grad"),
        }
        self.texture_function_operations = dict(GLSL_TEXTURE_FUNCTION_OPERATIONS)
        self.texture_function_operations.update(
            {name: operation for name, (_, operation) in legacy_texture_aliases.items()}
        )
        # The CrossGL function of every texture function: a legacy GLSL name becomes the core function it aliases,
        # and CrossGL spells every core texture function the way GLSL does.
        self.texture_function_names = {
            name: name
            for name in self.texture_function_operations
            if name not in legacy_texture_aliases
        }
        self.texture_function_names.update(
            {name: canonical for name, (canonical, _) in legacy_texture_aliases.items()}
        )
        self.image_function_operations = dict(GLSL_IMAGE_FUNCTION_OPERATIONS)

        self.type_map = dict(GLSL_TYPE_MAP)

        # Shader-specific info
        self.uniform_vars = []
        self.inputs = []
        self.outputs = []
        self.local_vars = []
        self.structs_by_name = {}
        self.structured_buffer_names = set()
        self.structured_buffer_instance_members = {}
        self.structured_element_references = set()
        self.user_function_reference_parameters = {}
        self.converted_ssbo_struct_names = set()
        self.anonymous_ssbo_block_instances = {}
        self.anonymous_ssbo_block_structs = []
        self.anonymous_ssbo_member_instances = {}
        self.interface_block_struct_names = set()
        self.flattened_uniform_block_instances = {}
        self.flattened_uniform_block_member_renames = {}
        self.emitted_cbuffer_member_names = set()
        self.variable_type_scopes = []
        self.function_name_renames = {}
        self.user_function_arities = set()
        self.overloaded_functions = {}
        self.glsl_function_return_types = {}
        self.struct_type_renames = {}

    def indent(self):
        return self.indent_str * self.indent_level

    def increase_indent(self):
        self.indent_level += 1

    def decrease_indent(self):
        self.indent_level -= 1

    def stage_struct_name(self):
        return "".join(part.capitalize() for part in self.shader_type.split("_"))

    def _qualifier_set(self, var):
        qualifiers = getattr(var, "qualifiers", None) or []
        return {str(q).lower() for q in qualifiers}

    def _is_input_var(self, var):
        io_type = str(getattr(var, "io_type", "") or "").upper()
        qualifiers = self._qualifier_set(var)
        return io_type == "IN" or "in" in qualifiers or "inout" in qualifiers

    def _is_output_var(self, var):
        io_type = str(getattr(var, "io_type", "") or "").upper()
        qualifiers = self._qualifier_set(var)
        return io_type == "OUT" or "out" in qualifiers or "inout" in qualifiers

    def _is_stage_io_var(self, var):
        return self._is_input_var(var) or self._is_output_var(var)

    def is_glsl_builtin_stage_io_var(self, var):
        if not isinstance(var, VariableNode):
            return False
        return str(getattr(var, "name", "")).startswith(
            "gl_"
        ) and self._is_stage_io_var(var)

    def stage_io_direction(self, var):
        directions = []
        io_type = str(getattr(var, "io_type", "") or "").upper()
        if io_type == "IN":
            directions.append("in")
        elif io_type == "OUT":
            directions.append("out")
        elif io_type == "INOUT":
            directions.append("inout")
        for qualifier in getattr(var, "qualifiers", []) or []:
            lowered = str(qualifier).lower()
            if lowered in {"in", "out", "inout"} and lowered not in directions:
                directions.append(lowered)
        return tuple(directions)

    def layout_conflict_value(self, value):
        return self.layout_value_to_string(value) if value is not None else None

    def merge_builtin_stage_io_layout(self, target, source):
        target_layout = dict(getattr(target, "layout", None) or {})
        for key, value in (getattr(source, "layout", None) or {}).items():
            normalized_key = str(key).lower()
            existing_key = next(
                (
                    target_key
                    for target_key in target_layout
                    if str(target_key).lower() == normalized_key
                ),
                None,
            )
            if existing_key is None:
                target_layout[key] = value
                continue
            existing_value = self.layout_conflict_value(target_layout[existing_key])
            new_value = self.layout_conflict_value(value)
            if existing_value != new_value:
                raise OpenGLSourceRefusal(
                    "Conflicting GLSL builtin redeclaration for "
                    f"'{target.name}': layout {existing_key}={existing_value} "
                    f"differs from {key}={new_value}"
                )
        target.layout = target_layout or None

    def merge_builtin_stage_io_qualifiers(self, target, source):
        target_qualifiers = list(getattr(target, "qualifiers", []) or [])
        for qualifier in getattr(source, "qualifiers", []) or []:
            if qualifier not in target_qualifiers:
                target_qualifiers.append(qualifier)
        target.qualifiers = target_qualifiers

    def validate_builtin_stage_io_array_metadata(self, target, source):
        for attr_name in ("is_array", "array_size", "array_sizes"):
            if getattr(target, attr_name, None) != getattr(source, attr_name, None):
                raise OpenGLSourceRefusal(
                    "Conflicting GLSL builtin redeclaration for "
                    f"'{target.name}': {attr_name} "
                    f"{getattr(target, attr_name, None)} differs from "
                    f"{getattr(source, attr_name, None)}"
                )

    def merge_builtin_stage_io_redeclaration(self, target, source):
        if getattr(target, "vtype", None) != getattr(source, "vtype", None):
            raise OpenGLSourceRefusal(
                "Conflicting GLSL builtin redeclaration for "
                f"'{target.name}': type {target.vtype} differs from {source.vtype}"
            )
        if self.stage_io_direction(target) != self.stage_io_direction(source):
            raise OpenGLSourceRefusal(
                "Conflicting GLSL builtin redeclaration for "
                f"'{target.name}': direction {self.stage_io_direction(target)} "
                f"differs from {self.stage_io_direction(source)}"
            )
        if getattr(target, "semantic", None) != getattr(source, "semantic", None):
            raise OpenGLSourceRefusal(
                "Conflicting GLSL builtin redeclaration for "
                f"'{target.name}': semantic {getattr(target, 'semantic', None)} "
                f"differs from {getattr(source, 'semantic', None)}"
            )
        self.validate_builtin_stage_io_array_metadata(target, source)
        self.merge_builtin_stage_io_layout(target, source)
        self.merge_builtin_stage_io_qualifiers(target, source)

    def deduplicate_builtin_stage_io_variables(self, variables):
        deduplicated = []
        by_key = {}
        for var in variables or []:
            if not self.is_glsl_builtin_stage_io_var(var):
                deduplicated.append(var)
                continue
            key = var.name
            existing = by_key.get(key)
            if existing is None:
                by_key[key] = var
                deduplicated.append(var)
                continue
            self.merge_builtin_stage_io_redeclaration(existing, var)
        return deduplicated

    def _is_resource_type(self, type_name):
        if not type_name:
            return False
        name = str(self.convert_type(type_name))
        return name in {
            "accelerationStructureEXT",
            "comparison_sampler",
        } or name.startswith(
            (
                "__sampler",
                "StructuredBuffer",
                "RWStructuredBuffer",
                "texture",
                "itexture",
                "utexture",
                "subpassInput",
                "isubpassInput",
                "usubpassInput",
                "sampler",
                "isampler",
                "usampler",
                "atomic_uint",
                "image",
                "iimage",
                "uimage",
                "i64image",
                "u64image",
            )
        )

    def _is_unsupported_extension_resource_type(self, type_name):
        if not type_name:
            return False
        return str(self.convert_type(type_name)).startswith("tensorARM<")

    def resource_function_descriptor(self, name):
        if name in self.texture_function_operations:
            return {
                "name": name,
                "function": self.texture_function_names[name],
                "resource": "texture",
                "operation": self.texture_function_operations[name],
            }
        if name in self.image_function_operations:
            return {
                "name": name,
                "function": name,
                "resource": "image",
                "operation": self.image_function_operations[name],
            }
        return None

    def push_variable_type_scope(self):
        self.variable_type_scopes.append({})

    def pop_variable_type_scope(self):
        self.variable_type_scopes.pop()

    def register_variable_type(self, var):
        if not self.variable_type_scopes:
            return
        name = getattr(var, "name", None)
        vtype = getattr(var, "vtype", None)
        if name and vtype:
            self.variable_type_scopes[-1][name] = vtype
            # An array's element type is its vtype; the "[]" key records the array itself for expression typing.
            array_key = ARRAY_VARIABLE_KEY_PREFIX + name
            if getattr(var, "is_array", False) or getattr(var, "array_sizes", None):
                self.variable_type_scopes[-1][array_key] = True
            else:
                self.variable_type_scopes[-1].pop(array_key, None)

    def register_parameter_type(self, param):
        if isinstance(param, VariableNode):
            self.register_variable_type(param)
            return
        if isinstance(param, tuple) and len(param) == 2:
            param_type, param_name = param
            if self.variable_type_scopes:
                self.variable_type_scopes[-1][param_name] = param_type

    def lookup_variable_type(self, name):
        for scope in reversed(self.variable_type_scopes):
            if name in scope:
                return scope[name]
        return None

    def lookup_variable_is_array(self, name):
        for scope in reversed(self.variable_type_scopes):
            if name in scope:
                return bool(scope.get(ARRAY_VARIABLE_KEY_PREFIX + name))
        return False

    def expression_resource_type(self, expr):
        if isinstance(expr, VariableNode):
            return self.lookup_variable_type(expr.name)
        if isinstance(expr, ArrayAccessNode):
            return self.expression_resource_type(expr.array)
        if self.combined_sampler_constructor_parts(expr) is not None:
            # Vulkan GLSL ``sampler2DShadow(t, s)``: the constructor names the sampled type.
            while len(expr.args) == 1:  # ``nonuniformEXT(sampler2DShadow(t[i], s))``
                expr = expr.args[0]
            return self.function_call_name(expr)
        return None

    def texture_operand_expressions(self, expr):
        """CrossGL operands of a sampled texture: ``t``, or ``t, s`` for a Vulkan GLSL ``samplerX(t, s)``."""
        parts = self.combined_sampler_constructor_parts(expr)
        if parts is None:
            return [self.generate_expression(expr)]
        return [self.generate_expression(part) for part in parts]

    def expression_is_shadow_sampler(self, expr):
        return self.expression_shadow_sampler_type(expr) is not None

    def expression_shadow_sampler_type(self, expr):
        resource_type = self.expression_resource_type(expr)
        if not resource_type:
            return None
        resource_type = str(resource_type).split("[", 1)[0]
        if resource_type.endswith("Shadow"):
            return resource_type
        return None

    def shadow_gather_import_name(self, name, args):
        if not args or not self.expression_is_shadow_sampler(args[0]):
            return name
        if name == "textureGather" and len(args) >= 3:
            return "textureGatherCompare"
        if name == "textureGatherOffset" and len(args) >= 4:
            return "textureGatherCompareOffset"
        if name == "textureGatherOffsets" and len(args) >= 4:
            return "textureGatherCompareOffsets"
        return name

    def shadow_texture_compare_call(self, name, args):
        if name not in self.SHADOW_TEXTURE_COMPARE_FUNCTIONS or not args:
            return None

        sampler_type = self.expression_shadow_sampler_type(args[0])
        if sampler_type in self.SHADOW_SAMPLER_SEPARATE_COMPARE_TYPES:
            if name == "texture" and len(args) == 3:
                return self.SHADOW_TEXTURE_COMPARE_FUNCTIONS[name], [
                    *self.texture_operand_expressions(args[0]),
                    *[self.generate_expression(arg) for arg in args[1:]],
                ]
            return None

        if sampler_type not in self.SHADOW_SAMPLER_PACKED_COORD_SWIZZLES:
            return None

        if len(args) != self.SHADOW_TEXTURE_NATIVE_ARG_COUNTS[name]:
            return None

        coord_expr, compare_expr = self.shadow_texture_compare_coord_ref(
            args[1], sampler_type
        )
        call_args = [
            *self.texture_operand_expressions(args[0]),
            coord_expr,
            compare_expr,
            *[self.generate_expression(arg) for arg in args[2:]],
        ]
        return self.SHADOW_TEXTURE_COMPARE_FUNCTIONS[name], call_args

    def texture_lod_clamp_call(self, name, args):
        """CrossGL for a GL_ARB_sparse_texture_clamp call; shadow samplers split the reference out of ``P``."""
        sample_name, compare_name, operands = self.ARB_LOD_CLAMP_FUNCTIONS[name]
        rendered = [self.generate_expression(arg) for arg in args]
        if args:
            # A Vulkan GLSL ``samplerX(t, s)`` operand becomes the ``t, s`` pair.
            rendered[0] = ", ".join(self.texture_operand_expressions(args[0]))
        sampler_type = self.expression_shadow_sampler_type(args[0]) if args else None
        if sampler_type is None:
            return f"{sample_name}({', '.join(rendered)})"
        if sampler_type in self.SHADOW_SAMPLER_SEPARATE_COMPARE_TYPES:
            if name == "textureClampARB" and len(args) == 4:
                return f"{compare_name}({', '.join(rendered)})"
            raise TextureLodClampUnsupportedError(
                "cgl",
                name,
                f"GL_ARB_sparse_texture_clamp has no {name} overload for {sampler_type} with "
                f"{len(args)} arguments",
            )
        if sampler_type not in self.SHADOW_SAMPLER_PACKED_COORD_SWIZZLES:
            raise TextureLodClampUnsupportedError(
                "cgl", name, f"the shadow sampler type {sampler_type} is not supported"
            )
        if len(args) != 3 + operands:
            raise TextureLodClampUnsupportedError(
                "cgl",
                name,
                (
                    "a depth compare takes no LOD bias in CrossGL"
                    if len(args) == 4 + operands
                    else f"{name} on {sampler_type} takes {3 + operands} arguments, got {len(args)}"
                ),
            )
        coord_expr, compare_expr = self.shadow_texture_compare_coord_ref(
            args[1], sampler_type
        )
        call_args = [rendered[0], coord_expr, compare_expr, *rendered[2:]]
        return f"{compare_name}({', '.join(call_args)})"

    def legacy_shadow_texture_compare_call(self, name, args):
        compare_name = self.LEGACY_SHADOW_TEXTURE_COMPARE_FUNCTIONS.get(name)
        if compare_name is None or not args:
            return None

        sampler_type = self.expression_shadow_sampler_type(args[0])
        if sampler_type not in self.TWO_DIMENSIONAL_SHADOW_SAMPLERS:
            return None

        expected_arg_count = 3 if name.endswith("Lod") else 2
        if len(args) != expected_arg_count:
            return None

        coord_expr, compare_expr = self.shadow_texture_compare_coord_ref(
            args[1], sampler_type
        )
        call_args = [
            *self.texture_operand_expressions(args[0]),
            coord_expr,
            compare_expr,
        ]
        if name.endswith("Lod"):
            call_args.append(self.generate_expression(args[2]))
        return compare_name, call_args

    def shadow_projected_texture_compare_call(self, name, args):
        compare_name = self.SHADOW_PROJECTED_TEXTURE_COMPARE_FUNCTIONS.get(name)
        if compare_name is None or not args:
            return None

        sampler_type = self.expression_shadow_sampler_type(args[0])
        if sampler_type not in self.TWO_DIMENSIONAL_SHADOW_SAMPLERS:
            return None
        if len(args) != self.SHADOW_PROJECTED_TEXTURE_NATIVE_ARG_COUNTS[name]:
            return None

        projected_coord, compare_ref = self.shadow_projected_texture_coord_ref(args[1])
        call_args = [
            *self.texture_operand_expressions(args[0]),
            projected_coord,
            compare_ref,
        ]
        call_args.extend(self.generate_expression(arg) for arg in args[2:])
        return compare_name, call_args

    def shadow_projected_texture_coord_ref(self, coord_ref):
        coord_expr = self.generate_expression(coord_ref)
        return (
            self.swizzle_expression(coord_expr, "xyw"),
            self.swizzle_expression(coord_expr, "z"),
        )

    def shadow_texture_compare_coord_ref(self, coord_ref, sampler_type):
        coord_swizzle, compare_swizzle = self.SHADOW_SAMPLER_PACKED_COORD_SWIZZLES[
            sampler_type
        ]
        constructor_split = self.shadow_texture_constructor_coord_ref(
            coord_ref, coord_swizzle
        )
        if constructor_split is not None:
            return constructor_split

        coord_expr = self.generate_expression(coord_ref)
        return (
            self.swizzle_expression(coord_expr, coord_swizzle),
            self.swizzle_expression(coord_expr, compare_swizzle),
        )

    def shadow_texture_constructor_coord_ref(self, coord_ref, coord_swizzle):
        if not isinstance(coord_ref, FunctionCallNode):
            return None

        constructor_name = self.function_call_name(coord_ref)
        if constructor_name not in {"vec3", "vec4", "dvec3", "dvec4"}:
            return None

        args = list(getattr(coord_ref, "args", []) or [])
        if len(args) == 2:
            return self.generate_expression(args[0]), self.generate_expression(args[1])

        if coord_swizzle == "xy" and len(args) == 3:
            return (
                "vec2("
                + ", ".join(self.generate_expression(arg) for arg in args[:2])
                + ")",
                self.generate_expression(args[2]),
            )

        if coord_swizzle == "xyz":
            if len(args) == 3:
                return (
                    "vec3("
                    + ", ".join(self.generate_expression(arg) for arg in args[:2])
                    + ")",
                    self.generate_expression(args[2]),
                )
            if len(args) == 4:
                return (
                    "vec3("
                    + ", ".join(self.generate_expression(arg) for arg in args[:3])
                    + ")",
                    self.generate_expression(args[3]),
                )

        return None

    def swizzle_expression(self, expression, swizzle):
        identifier_or_member = (
            r"^[A-Za-z_][A-Za-z0-9_]*"
            r"(?:\[[^\]]+\])?"
            r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*$"
        )
        if re.match(identifier_or_member, expression):
            return f"{expression}.{swizzle}"
        if expression.startswith("(") and expression.endswith(")"):
            return f"{expression}.{swizzle}"
        return f"({expression}).{swizzle}"

    def combined_sampler_constructor_parts(self, node):
        """The texture and sampler of a Vulkan GLSL ``samplerX(t, s)``, or ``None``.

        ``nonuniformEXT(samplerX(t[i], s))`` marks the constructed value, which CrossGL does not have, so the
        marker moves to the indices that select it.
        """
        if not isinstance(node, FunctionCallNode):
            return None
        if self.function_call_name(node) == "nonuniformEXT" and len(node.args) == 1:
            parts = self.combined_sampler_constructor_parts(node.args[0])
            return parts and tuple(self.with_nonuniform_index(part) for part in parts)
        if len(node.args) != 2:
            return None

        constructor_name = self.function_call_name(node)
        if not isinstance(constructor_name, str):
            return None

        if not constructor_name.startswith(("sampler", "isampler", "usampler")):
            return None

        return node.args[0], node.args[1]

    def with_nonuniform_index(self, operand):
        """``t[i]`` as ``t[nonuniformEXT(i)]``; an operand that is no array element is unchanged."""
        if not isinstance(operand, ArrayAccessNode):
            return operand
        index = operand.index
        marked = (
            isinstance(index, FunctionCallNode)
            and self.function_call_name(index) == "nonuniformEXT"
        )
        if marked:
            return operand
        return ArrayAccessNode(
            operand.array, FunctionCallNode("nonuniformEXT", [index])
        )

    def texture_function_arguments(self, args, operation=None):
        if not args:
            return []

        combined_sampler = self.combined_sampler_constructor_parts(args[0])
        if combined_sampler is None:
            return [self.generate_expression(arg) for arg in args]

        texture_arg, sampler_arg = combined_sampler
        if operation in {"fetch", "query_size", "query_levels", "query_samples"}:
            return [
                self.generate_expression(texture_arg),
                *[self.generate_expression(arg) for arg in args[1:]],
            ]

        return [
            self.generate_expression(texture_arg),
            self.generate_expression(sampler_arg),
            *[self.generate_expression(arg) for arg in args[1:]],
        ]

    def sanitize_crossgl_identifier(self, name):
        if name in CROSSGL_RESERVED_IDENTIFIERS:
            return f"{name}_"
        return name

    def collect_function_name_renames(self, shader):
        renames = {}
        used_names = None
        for function in getattr(shader, "functions", []) or []:
            name = getattr(function, "name", None)
            if not name or name == "main" or name in renames:
                continue
            safe_name = self.sanitize_crossgl_identifier(name)
            # The CrossGL parser treats these names as intrinsics in calls.
            if name in WAVE_INTRINSICS or name in GLSL_SUBGROUP_FUNCTIONS:
                safe_name = f"{name}_"
            if safe_name == name:
                continue
            if used_names is None:
                used_names = self.declared_crossgl_names(shader)
                used_names.update(instance_block_member_names(shader))
            while safe_name in used_names:
                safe_name += "_"
            renames[name] = safe_name
            used_names.add(safe_name)
        return renames

    def format_function_name(self, name):
        return declared_name(self.function_name_renames, name)

    def _is_image_resource_type(self, type_name):
        if not type_name:
            return False
        return str(type_name).startswith(
            ("image", "iimage", "uimage", "i64image", "u64image")
        )

    def supports_image_format_metadata(self, type_name):
        return self._is_image_resource_type(type_name)

    def _is_buffer_qualified(self, var):
        return "buffer" in self._qualifier_set(var)

    def ssbo_binding_attribute_suffix(self, var):
        layout = getattr(var, "layout", None) or {}
        attributes = []
        descriptor_set = layout.get("set")
        self.append_concrete_descriptor_attribute(attributes, "set", descriptor_set)
        binding = layout.get("binding")
        self.append_concrete_descriptor_attribute(attributes, "binding", binding)
        return f" {' '.join(attributes)}" if attributes else ""

    def ssbo_block_attribute_suffix(self, var):
        layout = getattr(var, "layout", None) or {}
        layout_names = self.ssbo_block_layout_names(var)
        attributes = [f"@glsl_buffer_block({', '.join(layout_names)})"]
        if self.is_shader_record_buffer_block(var):
            self.validate_shader_record_layout(var)

        descriptor_set = layout.get("set")
        self.append_concrete_descriptor_attribute(attributes, "set", descriptor_set)

        binding = self.ssbo_binding(var)
        self.append_concrete_descriptor_attribute(attributes, "binding", binding)

        qualifiers = self._qualifier_set(var)
        for qualifier in ("coherent", "volatile", "restrict", "readonly", "writeonly"):
            if qualifier in qualifiers:
                attributes.append(f"@{qualifier}")
        attributes.extend(self.vulkan_memory_model_qualifier_attributes(var))

        return " " + " ".join(attributes)

    def ssbo_binding(self, var):
        layout = getattr(var, "layout", None) or {}
        return layout.get("binding")

    def ssbo_block_layout_names(self, var):
        layout = (
            getattr(var, "layout", None) or getattr(var, "interface_layout", None) or {}
        )
        layout_names = []
        for name, value in layout.items():
            normalized = str(name).lower()
            if value is not None:
                continue
            if normalized in self.BUFFER_BLOCK_LAYOUT_QUALIFIERS:
                layout_names.append(normalized)
            elif normalized == "shaderrecordext":
                layout_names.append("shaderRecordEXT")
        return layout_names or ["std430"]

    def is_shader_record_buffer_block(self, var):
        return any(
            str(layout_name).lower() == "shaderrecordext"
            for layout_name in self.ssbo_block_layout_names(var)
        )

    def validate_shader_record_layout(self, var):
        if self.ssbo_binding(var) is not None:
            raise OpenGLSourceRefusal(
                "GLSL shaderRecordEXT buffer blocks cannot declare binding layout "
                "qualifiers"
            )

    def ssbo_element_member(self, var):
        if not self._is_buffer_qualified(var):
            return None
        if self.is_shader_record_buffer_block(var):
            return None

        struct = self.structs_by_name.get(getattr(var, "vtype", None))
        if struct is not None:
            members = getattr(struct, "members", None) or getattr(struct, "fields", [])
            if len(members) != 1:
                return None
            member = members[0]
            if not getattr(member, "is_array", False):
                return None
            # Only a block whose sole member is one runtime-sized dimension is an
            # element buffer.  A sized member ('float d[4]') is a fixed array that
            # whole-array reads and '.length()' observe, and 'float d[][4]' has
            # 'float[4]' elements; both keep the block form.
            array_sizes = getattr(member, "array_sizes", None)
            if array_sizes is not None and list(array_sizes) != [None]:
                return None
            if "std140" in self.ssbo_block_layout_names(
                var
            ) and not std140_stride_is_std430_stride(member.vtype):
                return None
            return member

        if getattr(var, "is_array", False):
            return var

        return None

    def ssbo_block_declaration(self, var):
        if not self._is_buffer_qualified(var):
            return None
        if self.ssbo_element_member(var) is not None:
            return None
        struct = self.structs_by_name.get(getattr(var, "vtype", None))
        if struct is None:
            return None
        return self.generate_variable_declaration(
            var, array_before_attributes=True
        ) + self.ssbo_block_attribute_suffix(var)

    def structured_buffer_type(self, var, member):
        base = (
            "StructuredBuffer"
            if "readonly" in self._qualifier_set(var)
            else "RWStructuredBuffer"
        )
        return f"{base}<{self.convert_type(member.vtype)}>"

    def prepare_structured_buffers(self, node):
        self.structs_by_name = {struct.name: struct for struct in node.structs}
        self.interface_block_struct_names = {
            struct.name
            for struct in node.structs
            if self.is_graphics_interface_block_struct(struct)
        }
        self.structured_buffer_names = set()
        self.structured_buffer_instance_members = {}
        self.structured_element_references = set()
        self.user_function_reference_parameters = {
            (function.name, len(function.params or [])): frozenset(
                position
                for position, param in enumerate(function.params or [])
                if isinstance(param, VariableNode)
                and {"out", "inout"} & set(self.stage_io_direction(param))
            )
            for function in getattr(node, "functions", []) or []
            if getattr(function, "name", None)
        }
        self.converted_ssbo_struct_names = set()
        self.anonymous_ssbo_block_instances = {}
        self.anonymous_ssbo_block_structs = []
        self.anonymous_ssbo_member_instances = {}
        self.variable_type_scopes = [{}]
        self.flattened_uniform_block_instances = {}
        self.collect_anonymous_ssbo_blocks(node)
        for var in getattr(node, "uniforms", []) or []:
            self.register_variable_type(var)
        for var in getattr(node, "global_variables", []) or []:
            self.register_variable_type(var)
        for var in getattr(node, "io_variables", []) or []:
            self.register_variable_type(var)
        for var in getattr(node, "constant", []) or []:
            self.register_variable_type(var)
        for var in getattr(node, "global_variables", []) or []:
            if self.is_anonymous_ssbo_member_variable(var):
                continue
            member = self.ssbo_element_member(var)
            if member is None:
                continue

            self.structured_buffer_names.add(var.name)
            if getattr(var, "vtype", None) in self.structs_by_name:
                self.converted_ssbo_struct_names.add(var.vtype)
                self.structured_buffer_instance_members[(var.name, member.name)] = True
            else:
                block_name = getattr(var, "interface_block", None)
                if block_name:
                    self.converted_ssbo_struct_names.add(block_name)

    def collect_anonymous_ssbo_blocks(self, node):
        used_names = self.declared_crossgl_names(node)
        # The members of a uniform block with an instance name become global names.
        used_names.update(instance_block_member_names(node))
        for struct in getattr(node, "structs", []) or []:
            if not self.is_anonymous_ssbo_struct(struct):
                continue

            instance_name = self.unique_anonymous_ssbo_instance_name(
                struct.name, used_names
            )
            used_names.add(instance_name)
            self.anonymous_ssbo_block_instances[struct.name] = instance_name
            self.anonymous_ssbo_block_structs.append(struct)
            self.converted_ssbo_struct_names.add(struct.name)

            for member in getattr(struct, "members", []) or getattr(
                struct, "fields", []
            ):
                member_name = getattr(member, "name", None)
                if member_name:
                    self.anonymous_ssbo_member_instances[member_name] = instance_name

    def declared_crossgl_names(self, node):
        names = {"main"}
        for collection_name in (
            "constant",
            "functions",
            "global_variables",
            "io_variables",
            "uniforms",
            "structs",
        ):
            for item in getattr(node, collection_name, []) or []:
                name = getattr(item, "name", None)
                if name:
                    names.add(name)
        # A local or parameter of the same name would shadow the instance inside its function.
        names.update(function_variable_names(node))
        return names

    def is_anonymous_ssbo_struct(self, struct):
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(struct, "interface_qualifiers", []) or []
        }
        if "buffer" not in qualifiers:
            return False
        if getattr(struct, "interface_instance_name", None):
            return False
        layout = getattr(struct, "interface_layout", None) or {}
        # A block without an instance name puts its members in global scope, but they stay members of a buffer
        # (GLSL 4.60 section 4.3.9); declared as plain globals they became private or uniform variables.
        return "buffer_reference" not in {str(key).lower() for key in layout}

    def is_runtime_array_member(self, member):
        array_sizes = getattr(member, "array_sizes", None)
        if array_sizes and array_sizes[-1] is None:
            return True

        array_size = getattr(member, "array_size", None)
        if (
            getattr(member, "is_array", False)
            and array_size is None
            and not array_sizes
        ):
            return True

        member_type = getattr(member, "member_type", None)
        if (
            member_type is not None
            and hasattr(member_type, "element_type")
            and hasattr(member_type, "size")
            and member_type.size is None
        ):
            return True

        return str(getattr(member, "vtype", "")).rstrip().endswith("[]")

    def is_anonymous_ssbo_member_variable(self, var):
        block_name = getattr(var, "interface_block", None)
        if block_name not in self.anonymous_ssbo_block_instances:
            return False
        return getattr(var, "name", None) in self.anonymous_ssbo_member_instances

    def anonymous_ssbo_member_reference(self, name):
        if any(name in scope for scope in self.variable_type_scopes[1:]):
            return None
        instance_name = self.anonymous_ssbo_member_instances.get(name)
        if instance_name is None:
            return None
        return f"{instance_name}.{name}"

    def unique_anonymous_ssbo_instance_name(self, block_name, used_names):
        base = self.default_anonymous_ssbo_instance_name(block_name)
        candidate = base
        index = 2
        while candidate in used_names:
            candidate = f"{base}_{index}"
            index += 1
        return candidate

    def default_anonymous_ssbo_instance_name(self, block_name):
        text = re.sub(r"\W+", "_", str(block_name or "bufferBlock")).strip("_")
        text = text or "bufferBlock"
        text = text[0].lower() + text[1:]
        if text in CROSSGL_RESERVED_IDENTIFIERS:
            text = f"{text}_"
        return text

    def anonymous_ssbo_block_declaration(self, struct):
        layout = self.anonymous_ssbo_layout_prefix(struct)
        qualifiers = [
            str(qualifier)
            for qualifier in getattr(struct, "interface_qualifiers", []) or []
            if str(qualifier).lower() != "buffer"
        ]
        qualifier_prefix = f"{' '.join(qualifiers)} " if qualifiers else ""
        block_name = self.crossgl_struct_name(struct)
        instance_name = self.anonymous_ssbo_block_instances[struct.name]
        code = f"{layout} {qualifier_prefix}buffer {block_name} {{\n"
        self.increase_indent()
        block_qualifiers = {qualifier.lower() for qualifier in qualifiers}
        for member in getattr(struct, "members", []) or getattr(struct, "fields", []):
            code += self.indent() + self.anonymous_ssbo_member_declaration(
                member, block_qualifiers
            )
        self.decrease_indent()
        code += self.indent_str + f"}} {instance_name};"
        return code

    def anonymous_ssbo_layout_prefix(self, struct):
        layout = getattr(struct, "interface_layout", None) or {}
        parts = []
        seen = set()

        for layout_name in self.ssbo_block_layout_names(struct):
            normalized = str(layout_name).lower()
            if normalized not in seen:
                parts.append(layout_name)
                seen.add(normalized)

        for name, value in layout.items():
            normalized = str(name).lower()
            if value is None:
                if normalized not in seen:
                    parts.append(str(name))
                    seen.add(normalized)
                continue
            parts.append(f"{name} = {self.layout_value_to_string(value)}")

        return f"layout({', '.join(parts)})"

    def anonymous_ssbo_member_declaration(self, member, block_qualifiers=frozenset()):
        var_type = self.convert_type(getattr(member, "vtype", ""))
        var_name = getattr(member, "name", "")
        attributes = self.interface_member_layout_attribute_suffix(member)
        # The parser copies the block's qualifiers onto each member; the block header already carries them.
        attributes += "".join(
            f" {attribute}"
            for attribute in self.vulkan_memory_model_qualifier_attributes(member)
            if attribute[1:] not in block_qualifiers
        )
        return f"{var_type} {var_name}{self.array_suffix(member)}{attributes};\n"

    def structured_buffer_declaration(self, var):
        member = self.ssbo_element_member(var)
        if member is None:
            return None
        array_suffix = self.array_suffix(var)
        return (
            f"{self.structured_buffer_type(var, member)} {var.name}{array_suffix}"
            f"{self.ssbo_binding_attribute_suffix(var)}"
            f"{self.structured_buffer_memory_attribute_suffix(var)}"
            f"{self.element_layout_attribute_suffix(var, member)}"
        )

    def element_layout_attribute_suffix(self, var, member):
        """The mark of a ``scalar`` block's elements, which HLSL's structured buffers pack the same way.

        GL_EXT_scalar_block_layout: ``vec3 v[]`` has a stride of 12 bytes. A CrossGL structured buffer has std430's 16.
        """
        if "scalar" not in self.ssbo_block_layout_names(var) or member.vtype in {
            "float",
            "int",
            "uint",
        }:
            return ""
        return " @buffer_layout(hlsl_structured)"

    def structured_buffer_memory_attribute_suffix(self, var):
        """Carry the block's memory qualifiers onto its element-buffer form.

        ``StructuredBuffer`` already says ``readonly``; every other qualifier
        becomes the attribute the block form writes, so it reaches the target.
        """
        qualifiers = self._qualifier_set(var)
        attributes = [
            f"@{qualifier}"
            for qualifier in ("coherent", "volatile", "restrict", "writeonly")
            if qualifier in qualifiers
        ]
        attributes.extend(self.vulkan_memory_model_qualifier_attributes(var))
        return f" {' '.join(attributes)}" if attributes else ""

    def supported_image_formats(self):
        return set(SUPPORTED_IMAGE_FORMATS)

    def image_resource_attribute_suffix(self, var):
        var_type = getattr(var, "vtype", None)
        resource_type = self.convert_type(var_type)
        storage_attributes = self.storage_qualifier_attributes(var)
        if not self._is_resource_type(resource_type) and not storage_attributes:
            return ""

        attributes = []
        layout = getattr(var, "layout", None) or {}
        descriptor_set = layout.get("set")
        self.append_concrete_descriptor_attribute(attributes, "set", descriptor_set)
        binding = layout.get("binding")
        self.append_concrete_descriptor_attribute(attributes, "binding", binding)
        input_attachment_index = layout.get("input_attachment_index")
        if input_attachment_index is not None and "uniform" in self._qualifier_set(var):
            attributes.append(
                "@input_attachment_index("
                f"{self.layout_value_to_string(input_attachment_index)})"
            )
        offset = layout.get("offset")
        if var_type == "atomic_uint":
            # :mod:`.atomic_counter_offsets` resolved the implicit offsets and type-only defaults.
            resolved = getattr(var, atomic_counter_offsets.OFFSET, None)
            if resolved is not None and (resolved or offset is not None):
                attributes.append(f"@offset({resolved})")
            elif offset is not None:
                attributes.append(f"@offset({self.layout_value_to_string(offset)})")

        if self.supports_image_format_metadata(resource_type):
            supported_formats = self.supported_image_formats()
            for key in layout:
                format_name = str(key).lower()
                if format_name in supported_formats:
                    attributes.append(f"@{format_name}")
                    break

        qualifiers = {str(q).lower() for q in getattr(var, "qualifiers", []) or []}
        for qualifier in ("coherent", "volatile", "restrict", "readonly", "writeonly"):
            if qualifier in qualifiers:
                attributes.append(f"@{qualifier}")
        attributes.extend(self.vulkan_memory_model_qualifier_attributes(var))

        attributes.extend(storage_attributes)

        return f" {' '.join(attributes)}" if attributes else ""

    def precision_qualifier_attribute_suffix(self, var):
        qualifiers = {str(q).lower() for q in getattr(var, "qualifiers", []) or []}
        attributes = [
            f"@{qualifier}"
            for qualifier in ("lowp", "mediump", "highp")
            if qualifier in qualifiers
        ]
        return f" {' '.join(attributes)}" if attributes else ""

    def layout_attribute_suffix(self, layout):
        layout = layout or {}
        attributes = []
        for name in self.LAYOUT_ATTRIBUTE_NAMES:
            value = layout.get(name)
            if value is not None:
                attributes.append(f"@{name}({self.layout_value_to_string(value)})")
        for name in self.BARE_LAYOUT_ATTRIBUTE_NAMES:
            if name in layout and layout.get(name) is None:
                attributes.append(f"@{name}")
        return f" {' '.join(attributes)}" if attributes else ""

    def variable_layout_attribute_suffix(self, var):
        return self.layout_attribute_suffix(getattr(var, "layout", None))

    def interface_member_layout_attribute_suffix(self, var):
        if hasattr(var, "interface_member_layout"):
            return self.layout_attribute_suffix(
                getattr(var, "interface_member_layout", None)
            )
        return self.variable_layout_attribute_suffix(var)

    def storage_qualifier_attributes(self, var):
        qualifiers = {str(q).lower() for q in getattr(var, "qualifiers", []) or []}
        return [
            f"@{attribute}"
            for qualifier, attribute in self.STORAGE_QUALIFIER_ATTRIBUTES.items()
            if qualifier in qualifiers
        ]

    def is_buffer_reference_forward_declaration(self, var):
        if not isinstance(var, VariableNode):
            return False
        if getattr(var, "vtype", ""):
            return False
        layout = {str(key).lower() for key in getattr(var, "layout", None) or {}}
        return "buffer" in self._qualifier_set(var) and "buffer_reference" in layout

    def variable_qualifier_attribute_suffix(self, var, excluded_qualifiers=None):
        excluded_qualifiers = excluded_qualifiers or set()
        qualifiers = {str(q).lower() for q in getattr(var, "qualifiers", []) or []}
        attributes = [
            f"@{attribute}"
            for qualifier, attribute in self.VARIABLE_QUALIFIER_ATTRIBUTES.items()
            if qualifier in qualifiers and qualifier not in excluded_qualifiers
        ]
        attributes.extend(self.subroutine_qualifier_attributes(var))
        return f" {' '.join(attributes)}" if attributes else ""

    def vulkan_memory_model_qualifier_attributes(self, var):
        qualifiers = {str(q).lower() for q in getattr(var, "qualifiers", []) or []}
        memory_attributes = self.VULKAN_MEMORY_MODEL_QUALIFIER_ATTRIBUTES
        return [
            f"@{attribute}"
            for qualifier, attribute in memory_attributes.items()
            if qualifier in qualifiers
        ]

    def vulkan_memory_model_qualifier_attribute_suffix(self, var):
        attributes = self.vulkan_memory_model_qualifier_attributes(var)
        return f" {' '.join(attributes)}" if attributes else ""

    def subroutine_qualifier_attributes(self, node):
        attributes = []
        for qualifier in getattr(node, "qualifiers", []) or []:
            qualifier_text = str(qualifier)
            lowered = qualifier_text.lower()
            if lowered == "subroutine":
                attributes.append("@subroutine")
            elif lowered.startswith("subroutine(") and qualifier_text.endswith(")"):
                arguments = qualifier_text[qualifier_text.find("(") + 1 : -1]
                attributes.append(f"@subroutine({arguments})")
        return attributes

    def subroutine_qualifier_attribute_suffix(self, node):
        attributes = self.subroutine_qualifier_attributes(node)
        return f" {' '.join(attributes)}" if attributes else ""

    def is_subroutine_qualified(self, node):
        return any(
            str(qualifier).lower().startswith("subroutine")
            for qualifier in getattr(node, "qualifiers", []) or []
        )

    def is_qualifier_only_builtin_declaration(self, var):
        if not isinstance(var, VariableNode):
            return False
        if getattr(var, "vtype", ""):
            return False
        name = getattr(var, "name", "")
        if name not in self.VERTEX_BUILTIN_OUTPUT_TYPES:
            return False
        return bool(getattr(var, "qualifiers", None) or getattr(var, "layout", None))

    def builtin_specialization_constant_declaration(self, var):
        if getattr(var, "vtype", ""):
            return None
        layout = getattr(var, "layout", None) or {}
        if not self.layout_has_key(layout, "constant_id"):
            return None
        default = GLSL_BUILTIN_INT_LIMITS.get(getattr(var, "name", ""))
        if default is None:
            return None
        attributes = self.variable_layout_attribute_suffix(var)
        return f"const int {var.name}{attributes} = {default}"

    def qualifier_only_builtin_qualifiers(self, node):
        qualifiers_by_name = {}
        for var in getattr(node, "global_variables", []) or []:
            if not self.is_qualifier_only_builtin_declaration(var):
                continue
            builtin_qualifiers = qualifiers_by_name.setdefault(var.name, [])
            for qualifier in getattr(var, "qualifiers", []) or []:
                if qualifier not in builtin_qualifiers:
                    builtin_qualifiers.append(qualifier)
        return qualifiers_by_name

    def apply_builtin_redeclaration_qualifiers(self, vars_, qualifiers_by_name):
        for var in vars_:
            qualifiers = qualifiers_by_name.get(getattr(var, "name", None))
            if not qualifiers:
                continue
            var_qualifiers = list(getattr(var, "qualifiers", None) or [])
            for qualifier in qualifiers:
                if qualifier not in var_qualifiers:
                    var_qualifiers.append(qualifier)
            var.qualifiers = var_qualifiers

    def builtin_output_qualifiers(self, name, qualifiers_by_name):
        qualifiers = ["out"]
        for qualifier in qualifiers_by_name.get(name, []):
            if qualifier not in qualifiers:
                qualifiers.append(qualifier)
        return qualifiers

    def interface_qualifier_attribute_suffix(self, var):
        block_qualifiers = {"in", "out", "inout"}
        qualifiers = [str(q).lower() for q in getattr(var, "qualifiers", []) or []]
        attributes = []
        for qualifier in qualifiers:
            if qualifier in block_qualifiers:
                continue
            mapped = self.INTERFACE_QUALIFIER_NAMES.get(qualifier)
            if mapped is not None and mapped not in attributes:
                attributes.append(mapped)
        return (
            f" {' '.join(f'@{attribute}' for attribute in attributes)}"
            if attributes
            else ""
        )

    def stage_struct_member_attribute_suffix(self, var):
        return self.variable_layout_attribute_suffix(
            var
        ) + self.variable_qualifier_attribute_suffix(var)

    def fragment_output_location_attribute(self, var, index=0):
        layout = getattr(var, "layout", None) or {}
        if layout.get("location") is not None:
            return ""
        return f" @location({index})"

    def fragment_return_attribute_suffix(self, var, index=0):
        semantic = self.semantic_attribute_suffix(getattr(var, "semantic", None))
        if semantic:
            return semantic
        return (
            self.variable_layout_attribute_suffix(var)
            + self.fragment_output_location_attribute(var, index)
            + self.interface_qualifier_attribute_suffix(var)
            + self.variable_qualifier_attribute_suffix(var)
        )

    def semantic_attribute_suffix(self, semantic):
        mapped = self.map_hlsl_style_semantic(semantic)
        return f" {self.crossgl_attribute_reference(mapped)}" if mapped else ""

    def crossgl_attribute_reference(self, name):
        if name in CROSSGL_RESERVED_IDENTIFIERS:
            return f"@{name}"
        return f"@ {name}"

    def map_hlsl_style_semantic(self, semantic):
        if not semantic:
            return ""

        semantic = str(semantic)
        semantic_upper = semantic.upper()
        target_match = re.fullmatch(r"SV_TARGET(\d*)", semantic_upper)
        if target_match:
            target_index = target_match.group(1)
            return f"gl_FragData[{target_index}]" if target_index else "gl_FragColor"
        return semantic

    def is_fragment_explicit_entry_return(self, function):
        if self.shader_type != "fragment" or function is None:
            return False
        return_type = getattr(function, "return_type", None)
        return bool(return_type and str(return_type) != "void")

    def fragment_uses_direct_output_declarations(
        self, fragment_writes_builtin_output=False
    ):
        """Whether the fragment entry keeps its colour outputs as declarations instead of returning one.

        ``fragment_writes_builtin_output`` says whether ``main`` writes depth, the sample mask or the stencil
        reference; those stay stage-level writes, so the colour outputs must stay stage-level too.
        """
        return self.shader_type == "fragment" and (
            len(self.outputs) > 1
            or any(getattr(output, "is_array", False) for output in self.outputs)
            or fragment_writes_builtin_output
        )

    def main_writes_name(self, node, name, shader_type=None):
        if shader_type is not None and self.shader_type != shader_type:
            return False
        for function in getattr(node, "functions", []) or []:
            if getattr(function, "name", None) != "main":
                continue
            return self.statements_write_name(getattr(function, "body", []) or [], name)
        return False

    def fragment_main_writes_name(self, node, name):
        return self.main_writes_name(node, name, shader_type="fragment")

    def statements_write_name(self, statements, name):
        return any(
            self.statement_writes_name(statement, name) for statement in statements
        )

    def statement_writes_name(self, statement, name):
        if isinstance(statement, AssignmentNode):
            return self.expression_base_name(getattr(statement, "left", None)) == name

        for child_name in (
            "then_branch",
            "if_body",
            "else_branch",
            "else_body",
            "else_if_chain",
            "else_if_bodies",
            "body",
            "statements",
            "cases",
            "default_case",
            "default",
        ):
            child = getattr(statement, child_name, None)
            if child is None:
                continue
            if self.child_writes_name(child, name):
                return True
        return False

    def child_writes_name(self, child, name):
        if isinstance(child, list):
            return any(self.child_writes_name(item, name) for item in child)
        if isinstance(child, tuple):
            return any(self.child_writes_name(item, name) for item in child)
        return self.statement_writes_name(child, name)

    def generate_stage_struct_member(self, var):
        var_type = self.convert_type(var.vtype)
        var_name = var.name
        qualifier_prefix = self.interface_member_qualifier_prefix(var)
        if qualifier_prefix:
            qualifier_prefix += " "
        semantic = self.semantic_attribute_suffix(getattr(var, "semantic", None))
        array_suffix = self.array_suffix(var)
        attributes = self.stage_struct_member_attribute_suffix(var)
        return f"{qualifier_prefix}{var_type} {var_name}{array_suffix}{attributes}{semantic};\n"

    def interface_member_qualifier_prefix(self, var):
        block_qualifiers = {"in", "out", "inout", "patch"}
        qualifiers = [str(q).lower() for q in getattr(var, "qualifiers", []) or []]
        emitted = []
        for qualifier in qualifiers:
            if qualifier in block_qualifiers:
                continue
            mapped = self.INTERFACE_QUALIFIER_NAMES.get(qualifier)
            if mapped is not None and mapped not in emitted:
                emitted.append(mapped)
        return " ".join(emitted)

    # Qualifiers that do not give a global a storage class (GLSL 4.60 sections 4.5-4.7, 4.8 and 4.10).
    _NON_STORAGE_QUALIFIERS = frozenset(
        {"highp", "mediump", "lowp", "precise", "invariant"}
    )

    def private_global_prefix(self, var):
        """``static`` for a global without a storage qualifier, which GLSL makes private to each invocation.

        GLSL 4.60 section 4.3: a global with no storage qualifier is neither shared nor visible to the API; it
        is a plain variable each invocation reads and writes. A CrossGL global without a qualifier is a
        uniform, so the private one carries ``static``, the CrossGL storage class for per-invocation globals.
        """
        qualifiers = {str(q).lower() for q in getattr(var, "qualifiers", None) or []}
        if qualifiers - self._NON_STORAGE_QUALIFIERS:
            return ""
        if getattr(var, "is_const", False):
            return ""
        if self._is_resource_type(self.variable_declaration_type(var)):
            return ""
        return "static "

    def interface_qualifier_prefix(self, var):
        qualifiers = [str(q).lower() for q in getattr(var, "qualifiers", []) or []]
        emitted = []
        for qualifier in qualifiers:
            mapped = self.INTERFACE_QUALIFIER_NAMES.get(qualifier)
            if mapped is not None and mapped not in emitted:
                emitted.append(mapped)
        return " ".join(emitted)

    def layout_value_to_string(self, value):
        folded = self.evaluate_integer_layout_constant(value)
        if folded is not None:
            return str(folded)
        if isinstance(value, str):
            return value
        return self.generate_expression(value)

    def concrete_integer_layout_value_to_string(self, value):
        folded = self.evaluate_integer_layout_constant(value)
        if folded is not None:
            return str(folded)
        if isinstance(value, str):
            folded = self.integer_number_literal_value(value)
            if folded is not None:
                return str(folded)
        return None

    def append_concrete_descriptor_attribute(self, attributes, name, value):
        if value is None:
            return
        value_text = self.concrete_integer_layout_value_to_string(value)
        if value_text is not None:
            attributes.append(f"@{name}({value_text})")

    def evaluate_integer_layout_constant(self, value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, NumberNode):
            return self.integer_number_literal_value(value.value)
        if isinstance(value, UnaryOpNode):
            operand = self.evaluate_integer_layout_constant(value.operand)
            if operand is None:
                return None
            operator = folded_operator(value.op)
            if operator == "+":
                return operand
            if operator == "-":
                return -operand
            if operator == "~":
                return ~operand
            return None
        if isinstance(value, BinaryOpNode):
            left = self.evaluate_integer_layout_constant(value.left)
            right = self.evaluate_integer_layout_constant(value.right)
            if left is None or right is None:
                return None
            operator = folded_operator(value.op)
            if operator == "+":
                return left + right
            if operator == "-":
                return left - right
            if operator == "*":
                return left * right
            if operator == "/" and right != 0:
                sign = -1 if (left < 0) ^ (right < 0) else 1
                return sign * (abs(left) // abs(right))
            if operator == "%" and right != 0:
                sign = -1 if (left < 0) ^ (right < 0) else 1
                quotient = sign * (abs(left) // abs(right))
                return left - quotient * right
            if operator == "<<" and right >= 0:
                return left << right
            if operator == ">>" and right >= 0:
                return left >> right
            if operator == "&":
                return left & right
            if operator == "|":
                return left | right
            if operator == "^":
                return left ^ right
        return None

    def integer_number_literal_value(self, value):
        text = self.normalize_number_literal(value)
        if text.lower().endswith("u"):
            text = text[:-1]
        if re.fullmatch(r"0[xX][0-9a-fA-F]+", text):
            return int(text, 16)
        if re.fullmatch(r"0[0-7]+", text):
            return int(text, 8)
        if re.fullmatch(r"\d+", text):
            return int(text, 10)
        return None

    def format_layout(self, layout_entry):
        layout = (
            layout_entry.get("layout", {}) if isinstance(layout_entry, dict) else {}
        )
        qualifiers = (
            layout_entry.get("qualifiers", []) if isinstance(layout_entry, dict) else []
        )
        parts = []
        for key, value in layout.items():
            if value is None:
                parts.append(str(key))
            else:
                parts.append(f"{key} = {self.layout_value_to_string(value)}")
        layout_str = f"layout({', '.join(parts)})" if parts else "layout()"
        if qualifiers:
            layout_str += " " + " ".join(qualifiers)
        declaration_type = (
            layout_entry.get("type") if isinstance(layout_entry, dict) else None
        )
        if declaration_type:
            layout_str += f" {declaration_type}"
        return layout_str.strip()

    def is_graphics_interface_block_struct(self, node):
        if not getattr(node, "interface_block", False):
            return False
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(node, "interface_qualifiers", []) or []
        }
        return bool(qualifiers & {"in", "out", "inout", "patch"})

    def is_graphics_interface_block_variable(self, var):
        block_name = getattr(var, "interface_block", None)
        return bool(block_name and block_name in self.interface_block_struct_names)

    def has_push_constant_layout(self, node):
        layout = getattr(node, "layout", None) or getattr(
            node, "interface_layout", None
        )
        return any(str(key).lower() == "push_constant" for key in layout or {})

    def is_push_constant_uniform(self, var):
        if self.has_push_constant_layout(var):
            return True

        block_name = getattr(var, "interface_block", None)
        if block_name is None:
            block_name = getattr(var, "vtype", None)
        block_struct = self.structs_by_name.get(block_name)
        return bool(block_struct and self.has_push_constant_layout(block_struct))

    def is_push_constant_interface_block_struct(self, struct):
        return bool(
            getattr(struct, "interface_block", False)
            and self.has_push_constant_layout(struct)
        )

    def is_descriptor_set_uniform_block_struct(self, struct):
        """Whether ``struct`` is a uniform block, which becomes a CrossGL ``cbuffer`` of its own.

        A uniform block is a host interface of its own: its block name, binding and member layout are what the host
        matches (GLSL 4.60 sections 4.3.9 and 4.4.5), so it keeps them whether or not it names a descriptor set.
        """
        if not getattr(struct, "interface_block", False):
            return False
        if self.has_push_constant_layout(struct):
            return False
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(struct, "interface_qualifiers", []) or []
        }
        return "uniform" in qualifiers or getattr(struct, "hlsl_cbuffer", False)

    def is_arrayed_descriptor_set_uniform_block_struct(self, struct):
        return self.is_descriptor_set_uniform_block_struct(struct) and getattr(
            struct, "interface_instance_is_array", False
        )

    def is_arrayed_descriptor_set_uniform_block(self, var):
        if not getattr(var, "is_array", False):
            return False
        block_name = self.uniform_block_name(var)
        block_struct = self.structs_by_name.get(block_name)
        return self.is_arrayed_descriptor_set_uniform_block_struct(block_struct)

    def push_constant_block_name(self, var):
        return self.uniform_block_name(var)

    def uniform_block_name(self, var):
        return getattr(var, "interface_block", None) or getattr(var, "vtype", None)

    def uniform_block_fields(self, block_name, uniforms):
        block_struct = self.structs_by_name.get(block_name)
        if block_struct is not None:
            return getattr(block_struct, "members", None) or getattr(
                block_struct, "fields", []
            )
        return uniforms

    def uniform_block_layout(self, block_name, uniforms):
        layout = {}
        block_struct = self.structs_by_name.get(block_name)
        if block_struct is not None:
            layout.update(getattr(block_struct, "interface_layout", None) or {})
        for uniform in uniforms:
            layout.update(getattr(uniform, "layout", None) or {})
        return layout

    def layout_value(self, layout, name):
        for key, value in (layout or {}).items():
            if str(key).lower() == name:
                return value
        return None

    def layout_has_key(self, layout, name):
        return any(str(key).lower() == name for key in layout or {})

    def cbuffer_field_output_names(self, block_name, uniforms, fields):
        output_names = {}
        block_seen = set()
        for field in fields:
            field_name = getattr(field, "name", None)
            if field_name is None:
                continue
            field_name = str(field_name)
            output_name = field_name
            if (
                output_name in self.emitted_cbuffer_member_names
                or output_name in block_seen
            ):
                output_name = self.unique_cbuffer_member_name(block_name, field_name)
            block_seen.add(output_name)
            self.emitted_cbuffer_member_names.add(output_name)
            output_names[field_name] = output_name

        self.record_flattened_uniform_block_instance(
            block_name, uniforms, fields, output_names
        )
        return output_names

    def uniform_block_instance_names(self, block_name, uniforms):
        block_struct = self.structs_by_name.get(block_name)
        instance_names = set()
        if block_struct is not None:
            instance_name = getattr(block_struct, "interface_instance_name", None)
            if instance_name:
                instance_names.add(str(instance_name).split("[", 1)[0])
        for uniform in uniforms or []:
            if getattr(uniform, "vtype", None) == block_name:
                instance_names.add(str(uniform.name).split("[", 1)[0])
        return instance_names

    def unique_cbuffer_member_name(self, block_name, field_name):
        safe_block_name = re.sub(r"\W+", "_", str(block_name or "Block")).strip("_")
        safe_block_name = safe_block_name or "Block"
        base_name = f"{safe_block_name}_{field_name}"
        candidate = base_name
        suffix = 1
        while candidate in self.emitted_cbuffer_member_names:
            candidate = f"{base_name}_{suffix}"
            suffix += 1
        return candidate

    def record_flattened_uniform_block_instance(
        self, block_name, uniforms, fields, field_output_names=None
    ):
        field_names = {getattr(field, "name", None) for field in fields}
        field_names.discard(None)
        if not field_names:
            return

        for instance_name in self.uniform_block_instance_names(block_name, uniforms):
            if instance_name:
                self.flattened_uniform_block_instances[instance_name] = field_names
                renames = {
                    original: output
                    for original, output in (field_output_names or {}).items()
                    if original != output
                }
                if renames:
                    self.flattened_uniform_block_member_renames[instance_name] = renames

    def generate_push_constant_block(self, block_name, uniforms):
        fields = self.uniform_block_fields(block_name, uniforms)
        field_output_names = self.cbuffer_field_output_names(
            block_name, uniforms, fields
        )

        layout = self.uniform_block_layout(block_name, uniforms)
        # Push constants use std430 unless the block names std140 or scalar (GL_KHR_vulkan_glsl).
        buffer_layout = next(
            (
                name
                for name in ("std140", "scalar")
                if self.layout_has_key(layout, name)
            ),
            "std430",
        )
        result = (
            f"cbuffer {block_name} @push_constant @buffer_layout({buffer_layout}) {{\n"
        )
        self.increase_indent()
        result += self.uniform_block_member_lines(fields, field_output_names, uniforms)
        self.decrease_indent()
        result += self.indent_str + "};\n"
        return result

    def descriptor_set_uniform_block_name(self, var):
        if self.is_push_constant_uniform(
            var
        ) or self.is_arrayed_descriptor_set_uniform_block(var):
            return None

        block_name = self.uniform_block_name(var)
        if not block_name or block_name not in self.structs_by_name:
            return None

        block_struct = self.structs_by_name.get(block_name)
        layout = self.uniform_block_layout(block_name, [var])
        is_interface_block = bool(
            getattr(block_struct, "interface_layout", None)
            or getattr(var, "interface_block", None)
        )
        if not (
            self.is_descriptor_set_uniform_block_struct(block_struct)
            or (self.layout_has_key(layout, "binding") and not is_interface_block)
        ):
            return None
        return block_name

    def generate_arrayed_descriptor_set_uniform_block(self, var):
        """``uniform B { ... } name[N];`` as ``ConstantBuffer<B> name[N]``: ``N`` uniform buffers, one per element.

        An array of uniform blocks is an array of block instances, each backed by a buffer of its own (GLSL 4.60
        section 4.3.9), which a Vulkan binding holds as ``N`` descriptors. A ``uniform B name[N]`` would declare one
        buffer holding an array of ``B``.
        """
        block_name = self.uniform_block_name(var)
        attributes = self.descriptor_set_uniform_block_attribute_suffix(
            block_name, [var]
        ) + self.uniform_block_buffer_layout_suffix(block_name, [var])
        var_type = self.convert_type(block_name)
        array_suffix = self.array_suffix(var)
        return f"ConstantBuffer<{var_type}> {var.name}{array_suffix}{attributes};\n"

    def descriptor_set_uniform_block_attribute_suffix(self, block_name, uniforms):
        layout = self.uniform_block_layout(block_name, uniforms)
        attributes = []
        for name in ("set", "binding"):
            value = self.layout_value(layout, name)
            self.append_concrete_descriptor_attribute(attributes, name, value)
        return f" {' '.join(attributes)}" if attributes else ""

    def uniform_block_buffer_layout_suffix(self, block_name, uniforms):
        """The ``@buffer_layout`` of a uniform block: the memory layout the host writes it with.

        Uniform blocks use std140 unless they name ``std430`` or ``scalar`` (GLSL 4.60 section 4.4.5). ``shared`` and
        ``packed`` leave the offsets to the implementation, which the host must query; std140 is the layout every
        implementation accepts for them, so they are kept as std140 too. A block written in HLSL ``cbuffer`` syntax
        keeps the default HLSL packing of the generators, and a struct-typed loose uniform has no byte layout.
        """
        block_struct = self.structs_by_name.get(block_name)
        if (
            block_struct is None
            or not getattr(block_struct, "interface_block", False)
            or getattr(block_struct, "hlsl_cbuffer", False)
        ):
            # A struct-typed loose uniform is set through the API, not as buffer bytes.
            return ""
        layout = self.uniform_block_layout(block_name, uniforms)
        for name in ("std430", "scalar"):
            if self.layout_has_key(layout, name):
                return f" @buffer_layout({name})"
        return " @buffer_layout(std140)"

    def descriptor_set_uniform_block_output_name(self, block_name, uniforms):
        block_struct = self.structs_by_name.get(block_name)
        if block_struct is None:
            return block_name
        # A uniform block keeps its block name, which is what the host looks it up by (glGetUniformBlockIndex),
        # also when it has no layout qualifier, as GLSL ES 3.00 blocks usually do; its instance name is local.
        if (
            getattr(block_struct, "interface_layout", None)
            or getattr(block_struct, "hlsl_cbuffer", False)
            or self.is_descriptor_set_uniform_block_struct(block_struct)
        ):
            return block_name
        if len(uniforms) == 1 and getattr(uniforms[0], "name", None):
            return uniforms[0].name
        return block_name

    def generate_descriptor_set_uniform_block(self, block_name, uniforms):
        fields = self.uniform_block_fields(block_name, uniforms)
        field_output_names = self.cbuffer_field_output_names(
            block_name, uniforms, fields
        )

        attributes = self.descriptor_set_uniform_block_attribute_suffix(
            block_name, uniforms
        )
        attributes += self.uniform_block_buffer_layout_suffix(block_name, uniforms)
        output_name = self.descriptor_set_uniform_block_output_name(
            block_name, uniforms
        )
        result = f"cbuffer {output_name}{attributes} {{\n"
        self.increase_indent()
        result += self.uniform_block_member_lines(fields, field_output_names, uniforms)
        self.decrease_indent()
        result += self.indent_str + "};\n"
        return result

    def uniform_block_member_lines(self, fields, output_names, uniforms):
        """The members of a uniform or push-constant block, with their layout and memory qualifiers.

        Member layout qualifiers (``row_major``, ``offset``, ``align``) set the bytes the host writes (GLSL 4.60
        section 4.4.5), so they stay on the member. Memory qualifiers of the block's instance apply to every member.
        """
        instance_attributes = []
        for uniform in uniforms or []:
            if getattr(uniform, "interface_block", None) and uniform not in fields:
                for attribute in self.vulkan_memory_model_qualifier_attributes(uniform):
                    if attribute not in instance_attributes:
                        instance_attributes.append(attribute)
        lines = ""
        for field in fields:
            var_type = self.convert_type(getattr(field, "vtype", ""))
            var_name = output_names.get(getattr(field, "name", ""), "")
            array_suffix = self.array_suffix(field)
            suffix = self.interface_member_layout_attribute_suffix(field)
            attributes = list(instance_attributes)
            for attribute in self.vulkan_memory_model_qualifier_attributes(field):
                if attribute not in attributes:
                    attributes.append(attribute)
            if attributes:
                suffix += " " + " ".join(attributes)
            lines += self.indent() + f"{var_type} {var_name}{array_suffix}{suffix};\n"
        return lines

    def interface_block_attribute_prefix(self, node):
        if not self.is_graphics_interface_block_struct(node):
            return buffer_reference_attributes(self, node)

        attributes = []
        original_name = getattr(node, "glsl_interface_block_name", None)
        emitted_name = self.crossgl_struct_name(node)
        if original_name and original_name != emitted_name:
            attributes.append(f"@glsl_interface_block_name({original_name})")

        qualifiers = [
            str(qualifier)
            for qualifier in getattr(node, "interface_qualifiers", []) or []
        ]
        if qualifiers:
            attributes.append(f"@glsl_interface_block({', '.join(qualifiers)})")

        layout = getattr(node, "interface_layout", None) or {}
        for key in self.LAYOUT_ATTRIBUTE_NAMES:
            value = layout.get(key)
            if value is not None:
                attributes.append(f"@{key}({self.layout_value_to_string(value)})")

        instance_name = getattr(node, "interface_instance_name", None)
        if instance_name:
            attributes.append(f"@glsl_interface_instance({instance_name})")
            if getattr(node, "interface_instance_is_array", False):
                array_sizes = getattr(node, "interface_array_sizes", None) or []
                if not array_sizes:
                    array_size = getattr(node, "interface_array_size", None)
                    array_sizes = [array_size] if array_size is not None else []
                if not array_sizes or any(size is None for size in array_sizes):
                    attributes.append("@glsl_interface_array")
                else:
                    sizes = ", ".join(
                        self.generate_expression(size) for size in array_sizes
                    )
                    attributes.append(f"@glsl_interface_array({sizes})")

        return f"{' '.join(attributes)} " if attributes else ""

    def structs_for_crossgl_output(self, structs):
        structs = list(structs or [])
        builtin_counts = {}
        for struct in structs:
            if self.is_builtin_interface_block_struct(struct):
                builtin_counts[struct.name] = builtin_counts.get(struct.name, 0) + 1

        duplicate_builtin_names = {
            name for name, count in builtin_counts.items() if count > 1
        }
        if not duplicate_builtin_names:
            return self.assign_duplicate_interface_block_names(structs)

        selected = {}
        selected_index = {}
        output = []
        for struct in structs:
            if (
                self.is_builtin_interface_block_struct(struct)
                and struct.name in duplicate_builtin_names
            ):
                if struct.name not in selected:
                    selected[struct.name] = struct
                    selected_index[struct.name] = len(output)
                    output.append(struct)
                    continue

                if self.builtin_interface_block_priority(
                    struct
                ) > self.builtin_interface_block_priority(selected[struct.name]):
                    selected[struct.name] = struct
                    output[selected_index[struct.name]] = struct
                continue

            output.append(struct)

        return self.assign_duplicate_interface_block_names(output)

    def assign_duplicate_interface_block_names(self, structs):
        interface_counts = {}
        for struct in structs:
            if self.is_builtin_interface_block_struct(struct):
                continue
            if self.is_graphics_interface_block_struct(struct):
                interface_counts[struct.name] = interface_counts.get(struct.name, 0) + 1

        duplicate_names = {
            name for name, count in interface_counts.items() if count > 1
        }
        if not duplicate_names:
            return self.assign_crossgl_safe_struct_names(structs)

        used_names = {getattr(struct, "name", "") for struct in structs}
        seen = {}
        for struct in structs:
            if (
                not self.is_graphics_interface_block_struct(struct)
                or struct.name not in duplicate_names
            ):
                continue

            index = seen.get(struct.name, 0)
            seen[struct.name] = index + 1
            if index == 0:
                continue

            original_name = struct.name
            emitted_name = self.unique_interface_block_crossgl_name(
                original_name, struct, used_names
            )
            used_names.add(emitted_name)
            struct.glsl_interface_block_name = original_name
            struct.crossgl_struct_name = emitted_name

        return self.assign_crossgl_safe_struct_names(structs)

    def assign_crossgl_safe_struct_names(self, structs):
        self.struct_type_renames = {}
        used_names = set()

        for struct in structs:
            original_name = getattr(struct, "name", "")
            emitted_name = self.crossgl_struct_name(struct)
            candidate = self.sanitize_crossgl_identifier(emitted_name)
            while candidate in used_names:
                candidate += "_"

            used_names.add(candidate)
            if candidate == emitted_name:
                continue

            if self.is_graphics_interface_block_struct(struct) and not getattr(
                struct, "glsl_interface_block_name", None
            ):
                struct.glsl_interface_block_name = original_name
            struct.crossgl_struct_name = candidate
            if original_name:
                self.struct_type_renames[original_name] = candidate

        return structs

    def unique_interface_block_crossgl_name(self, original_name, struct, used_names):
        suffix = self.interface_block_crossgl_name_suffix(struct)
        base = f"{original_name}_{suffix}" if suffix else f"{original_name}_block"
        candidate = base
        index = 1
        while candidate in used_names:
            index += 1
            candidate = f"{base}_{index}"
        return candidate

    def interface_block_crossgl_name_suffix(self, struct):
        qualifiers = [
            str(qualifier).lower()
            for qualifier in getattr(struct, "interface_qualifiers", []) or []
        ]
        for qualifier in ("out", "in", "inout"):
            if qualifier in qualifiers:
                return qualifier

        instance_name = getattr(struct, "interface_instance_name", None)
        if instance_name:
            return self.sanitize_identifier(instance_name)
        return "block"

    def crossgl_struct_name(self, node):
        return getattr(node, "crossgl_struct_name", getattr(node, "name", ""))

    def fallback_uniform_block_name(self, node, structs, extra_used_names=None):
        used_names = {"main"}
        used_names.update(
            name
            for name in (self.crossgl_struct_name(struct) for struct in structs or [])
            if name
        )
        for collection_name in (
            "constant",
            "functions",
            "global_variables",
            "io_variables",
            "uniforms",
        ):
            for item in getattr(node, collection_name, []) or []:
                name = getattr(item, "name", None)
                if name:
                    used_names.add(name)
        used_names.update(name for name in extra_used_names or set() if name)

        if "Uniforms" not in used_names:
            return "Uniforms"

        base_name = "GlobalUniforms"
        candidate = base_name
        index = 2
        while candidate in used_names:
            candidate = f"{base_name}_{index}"
            index += 1
        return candidate

    def is_builtin_interface_block_struct(self, node):
        if getattr(node, "name", None) not in self.BUILTIN_INTERFACE_BLOCK_NAMES:
            return False
        return self.is_graphics_interface_block_struct(node)

    def builtin_interface_block_priority(self, node):
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(node, "interface_qualifiers", []) or []
        }
        has_layout = bool(getattr(node, "interface_layout", None)) or any(
            getattr(member, "layout", None)
            for member in getattr(node, "members", []) or []
        )
        return (
            has_layout,
            "out" in qualifiers or "inout" in qualifiers,
            not bool(getattr(node, "interface_instance_name", None)),
        )

    def generate(self, ast):
        if ast is None:
            return "// Empty shader"

        if not isinstance(ast, ShaderNode):
            return f"// Unexpected AST node type: {type(ast)}"
        share_switch_declarations(ast)

        previous_shader_type = self.shader_type
        ast_shader_type = getattr(ast, "shader_type", None)
        if self.shader_type is None:
            self.shader_type = str(
                getattr(ast_shader_type, "value", ast_shader_type)
                or self.DEFAULT_SHADER_TYPE
            )
        try:
            return self.generate_shader(ast)
        finally:
            self.shader_type = previous_shader_type

    def generate_shader(self, node):
        refuse_unsupported_glsl_types(node, tensor_buffers=self.tensor_buffers)
        import_cooperative_matrices(self, node)
        import_cooperative_vectors(self, node)
        retype_shadow_textures(node)
        self.reset_glsl_shader_state(node)
        # Narrow integer results stored straight into a register of their own type (:mod:`.narrow_arithmetic`).
        self.glsl_narrow_stores = narrow_store_targets(node)

        fragment_uses_direct_outputs = self.collect_glsl_stage_builtin_writes(node)

        result, crossgl_structs = self.render_glsl_shader_interface(node)

        # Generate uniforms: split resource uniforms from constant data
        result = self.render_glsl_shader_globals(
            node, crossgl_structs, fragment_uses_direct_outputs, result
        )

        # Generate shader function
        result = self.render_glsl_stage_block(
            node, fragment_uses_direct_outputs, result
        )

        result += self.indent_str + "}\n"

        result += "}\n"

        return result

    def find_shadertoy_main_image(self, functions):
        for function in functions:
            if self.is_shadertoy_main_image(function):
                return function
        return None

    def is_shadertoy_main_image(self, function):
        if getattr(function, "name", None) != "mainImage":
            return False
        if getattr(function, "return_type", None) != "void":
            return False

        params = getattr(function, "params", None) or []
        if len(params) < 2:
            return False

        color_param, coord_param = params[:2]
        if not isinstance(color_param, VariableNode) or not isinstance(
            coord_param, VariableNode
        ):
            return False

        color_qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(color_param, "qualifiers", []) or []
        }
        coord_qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(coord_param, "qualifiers", []) or []
        }

        return (
            color_param.vtype == "vec4"
            and coord_param.vtype == "vec2"
            and bool(color_qualifiers & {"out", "inout"})
            and "out" not in coord_qualifiers
        )

    def generate_shadertoy_main_image_entrypoint(
        self, function, fragment_uses_direct_outputs
    ):
        color_param = function.params[0]
        color_type = self.convert_type(getattr(color_param, "vtype", None) or "vec4")
        local_color = "shadertoyFragColor"
        call_name = self.format_function_name(function.name)
        statements = [
            f"{color_type} {local_color};",
            f"{call_name}({local_color}, gl_FragCoord.xy);",
        ]

        if fragment_uses_direct_outputs:
            output_name = self.outputs[0].name if self.outputs else "gl_FragColor"
            statements.append(f"{output_name} = {local_color};")
        else:
            statements.append(f"return {local_color};")

        return statements

    def generate_struct(self, node):
        result = (
            f"{self.interface_block_attribute_prefix(node)}"
            f"struct {self.crossgl_struct_name(node)} {{\n"
        )

        self.increase_indent()
        members = getattr(node, "members", None) or getattr(node, "fields", [])
        for field in members:
            qualifier_prefix = ""
            if isinstance(field, dict):
                var_type = self.convert_type(field.get("type"))
                var_name = field.get("name")
                semantic = ""
                array_suffix = ""
            else:
                var_type = self.convert_type(getattr(field, "vtype", ""))
                var_name = getattr(field, "name", "")
                semantic = self.semantic_attribute_suffix(
                    getattr(field, "semantic", None)
                )
                array_suffix = self.array_suffix(field)
                qualifier_prefix = ""
                if self.is_graphics_interface_block_struct(node):
                    qualifier_prefix = self.interface_member_qualifier_prefix(field)
                    if qualifier_prefix:
                        qualifier_prefix += " "
                    semantic += self.interface_member_layout_attribute_suffix(field)
                    semantic += self.variable_qualifier_attribute_suffix(field)
                else:
                    semantic += self.interface_member_layout_attribute_suffix(field)
                    semantic += self.vulkan_memory_model_qualifier_attribute_suffix(
                        field
                    )
            result += (
                self.indent()
                + f"{qualifier_prefix}{var_type} {var_name}{array_suffix}{semantic};\n"
            )
        self.decrease_indent()

        result += self.indent() + "};"
        return result

    def array_suffix(self, node):
        array_sizes = getattr(node, "array_sizes", None)
        if array_sizes:
            return "".join(
                (
                    f"[{self.generate_array_size_expression(size)}]"
                    if size is not None
                    else "[]"
                )
                for size in array_sizes
            )
        if getattr(node, "array_size", None) is not None:
            return f"[{self.generate_array_size_expression(node.array_size)}]"
        if getattr(node, "is_array", False):
            return "[]"
        return ""

    def array_suffix_requires_type_position(self, node):
        array_sizes = getattr(node, "array_sizes", None)
        if array_sizes is None:
            array_size = getattr(node, "array_size", None)
            array_sizes = [array_size] if array_size is not None else []

        if len(array_sizes) < 2:
            return False

        return any(
            size is not None and "," in self.generate_array_size_expression(size)
            for size in array_sizes
        )

    def generate_array_size_expression(self, size):
        expression = self.generate_expression(size)
        if isinstance(size, FunctionCallNode) and isinstance(size.name, VariableNode):
            return f"({expression})"
        return expression

    def generate_function_parameter(self, param):
        if isinstance(param, tuple):  # (type, name)
            param_type, param_name = param
            return f"{self.convert_type(param_type)} {param_name}"
        if isinstance(param, VariableNode):
            if getattr(param, "is_variadic", False):
                return None
            declaration = self.generate_variable_declaration(
                param,
                array_before_attributes=True,
                memory_qualifier_prefix=False,
            )
            if self.is_implicit_value_array_parameter(param):
                declaration = f"in {declaration}"
            default_value = getattr(param, "default_value", None)
            if default_value is not None:
                declaration += f" = {self.generate_expression(default_value)}"
            return declaration
        return None

    def is_implicit_value_array_parameter(self, param):
        """Return whether an array parameter is passed by value without saying so.

        GLSL copies every parameter without ``out`` or ``inout`` into the
        callee, so a write to such an array changes only the callee's copy.
        CrossGL leaves an unqualified array parameter's mutation mode open, so
        the importer states the GLSL contract with an explicit ``in``, as the
        HLSL importer does. Arrays of samplers, images and other opaque types
        cannot be written and keep their declaration.
        """
        if not getattr(param, "array_sizes", None):
            return False
        if self._is_resource_type(self.variable_declaration_type(param)):
            return False
        qualifiers = self._qualifier_set(param)
        return not qualifiers & {"in", "out", "inout"}

    def generate_function(self, node):
        """Render one GLSL function node as a CrossGL function block."""
        self.push_variable_type_scope()
        for param in node.params:
            self.register_parameter_type(param)

        try:
            return_type = self.convert_type(node.return_type)
            name = self.format_function_name(node.name)
            attributes = (
                self.variable_layout_attribute_suffix(node)
                + self.subroutine_qualifier_attribute_suffix(node)
            ).strip()
            attribute_prefix = f"{attributes} " if attributes else ""

            params = []
            for param in node.params:
                param_decl = self.generate_function_parameter(param)
                if param_decl is not None:
                    params.append(param_decl)

            params_str = ", ".join(params)

            if self.is_function_prototype(node):
                return f"{attribute_prefix}{return_type} {name}({params_str});"

            result = f"{attribute_prefix}{return_type} {name}({params_str}) {{\n"

            self.increase_indent()
            for statement in self.generate_statement_sequence(node.body):
                result += self.indent() + statement + "\n"
            self.decrease_indent()

            result += self.indent() + "}"
            return result
        finally:
            self.pop_variable_type_scope()

    def is_function_prototype(self, node):
        return bool(getattr(node, "is_prototype", False))

    def function_signature(self, node):
        params = []
        for param in getattr(node, "params", []) or []:
            if isinstance(param, tuple):
                param_type = param[0]
            else:
                param_type = getattr(param, "vtype", None)
            params.append((self.convert_type(param_type), self.array_suffix(param)))
        return (
            getattr(node, "name", None),
            self.convert_type(node.return_type),
            tuple(params),
        )

    def generate_statement_sequence(self, statements):
        # A task shader's payload stores stay stores and EmitMeshTasksEXT stays a three-argument DispatchMesh:
        # semantics.glsl_mesh_stages passes the taskPayloadSharedEXT variable itself for HLSL and Metal.
        return [self.generate_statement(statement) for statement in statements]

    def function_call_name(self, node):
        name = getattr(node, "name", None)
        if isinstance(name, VariableNode):
            return name.name
        if isinstance(name, MemberAccessNode):
            return self.generate_member_access(name)
        return name

    def generate_statement(self, node):
        """Render a GLSL statement node as CrossGL source."""
        hint = import_assumption(self, node)
        if hint is not None:
            return hint
        if isinstance(node, AssignmentNode):
            return self.generate_assignment(node) + ";"
        elif isinstance(node, IfNode):
            return self.generate_if(node)
        elif isinstance(node, ForNode):
            return node.loop_attribute + self.generate_for(node)
        elif isinstance(node, WhileNode):
            return node.loop_attribute + self.generate_while(node)
        elif isinstance(node, DoWhileNode):
            return node.loop_attribute + self.generate_do_while(node)
        elif isinstance(node, ReturnNode):
            return self.generate_return(node) + ";"
        elif isinstance(node, VariableNode):
            ray_control = self.ray_control_statement(node)
            if ray_control is not None:
                return ray_control + ";"
            # GLSL starts a local's scope after its initializer (GLSL 4.60 section 4.2.2): the initializer
            # reads outer names, so the local is registered once the declaration is rendered.
            declaration = self.generate_variable_declaration(node)
            self.register_variable_type(node)
            return declaration + ";"
        elif isinstance(node, StructNode):
            return self.generate_struct(node)
        elif isinstance(node, FunctionCallNode):
            return self.generate_function_call(node) + ";"
        elif isinstance(node, SwitchNode):
            return self.generate_switch_statement(node)
        elif isinstance(node, BlockNode):
            return self.generate_block(node)
        elif isinstance(node, BreakNode):
            return "break;"
        elif isinstance(node, ContinueNode):
            return "continue;"
        elif isinstance(node, DiscardNode):
            return "discard;"
        elif isinstance(node, PostfixOpNode):
            return self.generate_expression(node) + ";"
        else:
            return self.generate_expression(node) + ";"

    def generate_assignment(self, node):
        if hasattr(node, "left") and hasattr(node, "right"):
            lhs = node.left
            rhs = node.right
            op = getattr(node, "operator", "=")

            if isinstance(lhs, VariableNode) and lhs.vtype:
                var_type = self.convert_type(lhs.vtype)
                var_name = lhs.name
                value = self.generate_expression(rhs)
                return f"{var_type} {var_name} {op} {value}"

            structured_length = self.structured_buffer_length_call(rhs)
            if structured_length is not None and op == "=":
                target = self.generate_expression(lhs)
                return f"buffer_dimensions({structured_length}, {target})"

            if op != "=" and self.is_structured_buffer_access(lhs):
                user_functions = {
                    name for name, _ in self.user_function_reference_parameters
                }
                if has_side_effects(lhs, user_functions):
                    # A load and a store would evaluate the index twice.
                    self.mark_structured_element_reference(lhs)
                    left_expr = self.generate_expression(lhs)
                    return f"{left_expr} {op} {self.generate_expression(rhs)}"

            structured_access = self.structured_buffer_access_parts(lhs)
            if structured_access is not None:
                buffer_expr, index_expr = structured_access
                value = self.generate_expression(rhs)
                if op != "=" and isinstance(rhs, AssignmentNode):
                    value = f"({value})"
                if op != "=":
                    compound_ops = {
                        "+=": "+",
                        "-=": "-",
                        "*=": "*",
                        "/=": "/",
                        "%=": "%",
                        "&=": "&",
                        "|=": "|",
                        "^=": "^",
                        "<<=": "<<",
                        ">>=": ">>",
                    }
                    binary_op = compound_ops.get(op)
                    if binary_op is None:
                        return None
                    current = f"buffer_load({buffer_expr}, {index_expr})"
                    value = f"{current} {binary_op} {value}"
                return f"buffer_store({buffer_expr}, {index_expr}, {value})"

            left_expr = self.generate_expression(lhs)
            right_expr = self.generate_expression(rhs)
            return f"{left_expr} {op} {right_expr}"

        return self.generate_expression(node)

    def is_condition_declaration(self, node):
        return (
            isinstance(node, VariableNode)
            and bool(getattr(node, "vtype", None))
            and getattr(node, "value", None) is not None
        )

    def generate_condition_expression(self, node):
        if self.is_condition_declaration(node):
            return node.name
        return self.generate_expression(node)

    def ray_control_statement(self, node):
        if getattr(node, "vtype", None):
            return None

        name = getattr(node, "name", None)
        mapped_name = self.function_map.get(name)
        if mapped_name not in {"AcceptHitAndEndSearch", "IgnoreHit"}:
            return None

        return f"{mapped_name}()"

    def generate_if(self, node):
        condition_node = getattr(node, "condition", None)
        if condition_node is None:
            condition_node = getattr(node, "if_condition", None)
        wraps_condition_declaration = self.is_condition_declaration(condition_node)
        result = ""
        if wraps_condition_declaration:
            self.register_variable_type(condition_node)
            result += "{\n"
            self.increase_indent()
            result += (
                self.indent()
                + self.generate_variable_declaration(condition_node)
                + ";\n"
            )

        condition = self.generate_condition_expression(condition_node)
        if_prefix = self.indent() if wraps_condition_declaration else ""
        result += if_prefix + f"if ({condition}) {{\n"

        # Generate if body
        self.increase_indent()
        for statement in getattr(node, "if_body", []) or []:
            result += self.indent() + self.generate_statement(statement) + "\n"
        self.decrease_indent()

        result += self.indent() + "}"

        else_if_chain = []
        if hasattr(node, "else_if_conditions") and hasattr(node, "else_if_bodies"):
            else_if_chain = list(zip(node.else_if_conditions, node.else_if_bodies))
        elif hasattr(node, "else_if_chain"):
            else_if_chain = node.else_if_chain

        for elif_condition, elif_body in else_if_chain:
            elif_cond = self.generate_expression(elif_condition)
            result += f" else if ({elif_cond}) {{\n"

            self.increase_indent()
            for statement in elif_body:
                result += self.indent() + self.generate_statement(statement) + "\n"
            self.decrease_indent()

            result += self.indent() + "}"

        if node.else_body:
            result += " else {\n"

            self.increase_indent()
            for statement in node.else_body:
                result += self.indent() + self.generate_statement(statement) + "\n"
            self.decrease_indent()

            result += self.indent() + "}"

        if wraps_condition_declaration:
            result += "\n"
            self.decrease_indent()
            result += self.indent() + "}"

        return result

    def generate_for(self, node):
        init = self.generate_for_clause(node.init)
        condition_node = node.condition
        wraps_condition_declaration = self.is_condition_declaration(condition_node)
        condition = (
            ""
            if wraps_condition_declaration
            else self.generate_expression(condition_node) if condition_node else ""
        )
        update_node = getattr(node, "update", None) or getattr(node, "iteration", None)
        if isinstance(update_node, list):
            iteration = ", ".join(
                self.generate_statement(update_part).rstrip(";")
                for update_part in update_node
            )
        else:
            iteration = (
                self.generate_statement(update_node).rstrip(";") if update_node else ""
            )

        result = f"for ({init}; {condition}; {iteration}) {{\n"
        self.increase_indent()
        if wraps_condition_declaration:
            self.register_variable_type(condition_node)
            result += (
                self.indent()
                + self.generate_variable_declaration(condition_node)
                + ";\n"
            )
            result += self.indent() + f"if (!{condition_node.name}) {{\n"
            self.increase_indent()
            result += self.indent() + "break;\n"
            self.decrease_indent()
            result += self.indent() + "}\n"
        for statement in node.body:
            result += self.indent() + self.generate_statement(statement) + "\n"
        self.decrease_indent()
        result += self.indent() + "}"
        return result

    def generate_for_clause(self, node):
        if node is None:
            return ""
        if isinstance(node, list):
            return self.generate_for_declaration_list(node)
        return self.generate_statement(node).rstrip(";")

    def generate_for_declaration_list(self, declarations):
        declarations = [decl for decl in declarations if decl is not None]
        if not declarations:
            return ""
        if not all(isinstance(decl, VariableNode) for decl in declarations):
            return ", ".join(self.generate_for_clause(decl) for decl in declarations)

        for decl in declarations:
            self.register_variable_type(decl)

        first = declarations[0]
        first_type = self.variable_declaration_type(first)
        first_qualifiers = list(getattr(first, "qualifiers", None) or [])
        if all(
            self.variable_declaration_type(decl) == first_type
            and list(getattr(decl, "qualifiers", None) or []) == first_qualifiers
            for decl in declarations
        ):
            prefix = self.for_declaration_prefix(first, first_type)
            declarators = []
            for decl in declarations:
                declarator = f"{decl.name}{self.array_suffix(decl)}"
                if getattr(decl, "value", None) is not None:
                    declarator += f" = {self.generate_expression(decl.value)}"
                declarators.append(declarator)
            return prefix + ", ".join(declarators)

        return ", ".join(
            self.generate_variable_declaration(decl) for decl in declarations
        )

    def for_declaration_prefix(self, node, var_type):
        qualifiers = {str(q).lower() for q in getattr(node, "qualifiers", None) or []}
        prefix_parts = []
        if "shared" in qualifiers:
            prefix_parts.append("shared")
        if getattr(node, "is_const", False) or "const" in qualifiers:
            prefix_parts.append("const")
        interface_prefix = self.interface_qualifier_prefix(node)
        if interface_prefix:
            prefix_parts.append(interface_prefix)
        return f"{' '.join(prefix_parts + [var_type])} "

    def generate_while(self, node):
        if self.is_condition_declaration(node.condition):
            self.register_variable_type(node.condition)
            condition_name = node.condition.name
            result = "while (true) {\n"
            self.increase_indent()
            result += (
                self.indent()
                + self.generate_variable_declaration(node.condition)
                + ";\n"
            )
            result += self.indent() + f"if (!{condition_name}) {{\n"
            self.increase_indent()
            result += self.indent() + "break;\n"
            self.decrease_indent()
            result += self.indent() + "}\n"
            for statement in node.body:
                result += self.indent() + self.generate_statement(statement) + "\n"
            self.decrease_indent()
            result += self.indent() + "}"
            return result

        condition = self.generate_expression(node.condition)
        result = f"while ({condition}) {{\n"
        self.increase_indent()
        for statement in node.body:
            result += self.indent() + self.generate_statement(statement) + "\n"
        self.decrease_indent()
        result += self.indent() + "}"
        return result

    def generate_do_while(self, node):
        condition = self.generate_expression(node.condition)
        result = "do {\n"
        self.increase_indent()
        for statement in node.body:
            result += self.indent() + self.generate_statement(statement) + "\n"
        self.decrease_indent()
        result += self.indent() + f"}} while ({condition});"
        return result

    def generate_block(self, node):
        result = "{\n"
        self.increase_indent()
        for statement in node.statements:
            result += self.indent() + self.generate_statement(statement) + "\n"
        self.decrease_indent()
        result += self.indent() + "}"
        return result

    def generate_return(self, node):
        if node.value is None:
            value = getattr(self, "entry_bare_return_value", None)
            return f"return {value}" if value else "return"
        return f"return {self.generate_expression(node.value)}"

    def generate_operand(self, node):
        """Render an operand, keeping an assignment operand as one group."""
        expression = self.generate_expression(node)
        if isinstance(node, AssignmentNode):
            return f"({expression})"
        return expression

    def generate_expression(self, node):
        """Render an OpenGL backend expression node as CrossGL syntax."""
        if node is None:
            return ""

        if isinstance(node, str):
            return node
        elif isinstance(node, NumberNode):
            return self.normalize_number_literal(node.value)
        elif isinstance(node, (int, float)):
            return str(node)
        elif isinstance(node, VariableNode):
            if self.shader_type in (
                "vertex",
                "fragment",
            ) and any(var.name == node.name for var in self.inputs):
                return f"input.{node.name}"
            if self.shader_type in ("vertex",) and any(
                var.name == node.name for var in self.outputs
            ):
                return f"output.{node.name}"
            ssbo_member = self.anonymous_ssbo_member_reference(node.name)
            if ssbo_member is not None:
                return ssbo_member
            view_index = import_view_index(node.name)
            if view_index is not None:
                return view_index
            return ARB_BALLOT_VARIABLES.get(node.name) or node.name
        elif isinstance(node, BinaryOpNode):
            operator = crossgl_operator(node.op)
            if operator == ",":
                # Assignment binds tighter than the comma operator.
                left = self.generate_expression(node.left)
                right = self.generate_expression(node.right)
                return f"({left}, {right})"
            left = self.generate_operand(node.left)
            right = self.generate_operand(node.right)
            left, right = converted_narrow_operands(self, node, left, right)
            equality = lower_aggregate_equality(self, node, left, right)
            if equality is not None:
                return equality
            return import_narrow_binary(self, node, left, operator, right)
        elif isinstance(node, UnaryOpNode):
            if node.op in {"++", "--", "&"}:
                self.mark_structured_element_reference(node.operand)
            operand = self.generate_operand(node.operand)
            operator = crossgl_operator(node.op)
            return import_narrow_unary(self, node, operator, operand)
        elif isinstance(node, PostfixOpNode):
            self.mark_structured_element_reference(node.operand)
            operand = self.generate_operand(node.operand)
            return f"({operand}{node.op})"
        elif isinstance(node, AssignmentNode):
            return self.generate_assignment(node)
        elif isinstance(node, FunctionCallNode):
            return self.generate_function_call(node)
        elif isinstance(node, MemberAccessNode):
            return self.generate_member_access(node)
        elif isinstance(node, ArrayAccessNode):
            return self.generate_array_access(node)
        elif isinstance(node, TernaryOpNode):
            condition = self.generate_operand(node.condition)
            chosen = [
                constructed_array(self, value, self.generate_operand(value))
                for value in (node.true_expr, node.false_expr)
            ]
            chosen = converted_narrow_values(
                self, (node.true_expr, node.false_expr), chosen
            )
            return f"({condition} ? {chosen[0]} : {chosen[1]})"
        elif isinstance(node, VectorConstructorNode):
            args = ", ".join(self.generate_expression(arg) for arg in node.args)
            return f"{self.convert_type(node.type_name)}({args})"
        elif isinstance(node, InitializerListNode):
            elements = ", ".join(
                self.generate_expression(element) for element in node.elements
            )
            return f"{{ {elements} }}"
        else:
            return str(node)

    def normalize_number_literal(self, value):
        text = str(value)
        double_float_match = DOUBLE_FLOAT_LITERAL_SUFFIX_RE.match(text)
        if double_float_match:
            return f"double({double_float_match.group('body')})"
        half_float_match = HALF_FLOAT_LITERAL_SUFFIX_RE.match(text)
        if half_float_match:
            # A float16_t literal keeps its type: `h * 0.5hf` is binary16 arithmetic, `h * 0.5` binary32.
            return f"float16_t({half_float_match.group('body')})"
        long_integer_match = LONG_INTEGER_LITERAL_SUFFIX_RE.match(text)
        if long_integer_match:
            # A 64-bit literal keeps its type: `~0ul` has 64 bits set, `~0u` has 32.
            body = long_integer_match.group("body")
            unsigned = "u" in long_integer_match.group("suffix").lower()
            return crossgl_legacy_octal(body + ("ul" if unsigned else "l"))
        match = SHORT_INTEGER_LITERAL_SUFFIX_RE.match(text)
        if not match:
            return crossgl_legacy_octal(text)
        suffix = match.group("suffix")
        if suffix[0].lower() == "u":
            return crossgl_legacy_octal(f"{match.group('body')}u")
        return crossgl_legacy_octal(match.group("body"))

    def generate_function_call(self, node):
        structured_length = self.structured_buffer_length_call(node)
        if structured_length is not None:
            # length() is an int (GLSL 4.60 section 4.1.9), a buffer's element count a uint.
            return f"int(buffer_dimensions({structured_length}))"

        name = node.name
        if isinstance(name, MemberAccessNode):
            name = self.generate_member_access(name)
        elif isinstance(name, VariableNode):
            name = name.name
        elif isinstance(name, ArrayAccessNode):
            name = self.generate_expression(name)
        self.mark_structured_reference_arguments(name, node.args)

        ray_query_call = self.generate_ray_query_method_call(name, node.args)
        if ray_query_call is not None:
            return ray_query_call

        if name == "expectEXT" and len(node.args) == 2:
            return self.generate_expression(node.args[0])

        if name == "helperInvocationEXT" and not node.args:
            return "gl_HelperInvocation"

        if name in _NV_INTERLOCKS and not node.args:
            # OpenGL ES has the functions of GL_ARB_fragment_shader_interlock in GL_NV_fragment_shader_interlock.
            return f"{name[:-2]}ARB()"

        subgroup_call = import_subgroup_call(self, name, node.args)
        if subgroup_call is not None:
            return subgroup_call

        hit_object_call = import_hit_object_call(self, name, node.args)
        if hit_object_call is not None:
            return hit_object_call

        sparse_call = import_sparse_texture_call(self, name, node.args)
        if sparse_call is not None:
            return sparse_call

        scoped_atomic_call = import_scoped_atomic_call(self, name, node.args)
        if scoped_atomic_call is not None:
            return scoped_atomic_call

        if name in self.ARB_LOD_CLAMP_FUNCTIONS:
            return self.texture_lod_clamp_call(name, node.args)

        legacy_shadow_texture_call = self.legacy_shadow_texture_compare_call(
            name, node.args
        )
        if legacy_shadow_texture_call is not None:
            compare_name, compare_args = legacy_shadow_texture_call
            return f"{compare_name}({', '.join(compare_args)})"

        shadow_texture_call = self.shadow_texture_compare_call(name, node.args)
        if shadow_texture_call is not None:
            compare_name, compare_args = shadow_texture_call
            return f"{compare_name}({', '.join(compare_args)})"

        shadow_projected_texture_call = self.shadow_projected_texture_compare_call(
            name, node.args
        )
        if shadow_projected_texture_call is not None:
            compare_name, compare_args = shadow_projected_texture_call
            return f"{compare_name}({', '.join(compare_args)})"

        name = self.shadow_gather_import_name(name, node.args)

        if name in [
            "vec2",
            "vec3",
            "vec4",
            "ivec2",
            "ivec3",
            "ivec4",
            "bvec2",
            "bvec3",
            "bvec4",
            "uvec2",
            "uvec3",
            "uvec4",
            "dvec2",
            "dvec3",
            "dvec4",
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
        ]:
            args = ", ".join(self.generate_expression(arg) for arg in node.args)
            return f"{self.convert_type(name)}({args})"

        if name in self.structs_by_name:
            args = ", ".join(self.generate_expression(arg) for arg in node.args)
            return f"{name}({args})"

        descriptor = self.resource_function_descriptor(name)
        mapped_name = self.mapped_function_name(name, node.args, descriptor)

        if descriptor is not None and descriptor.get("resource") == "texture":
            args = ", ".join(
                self.texture_function_arguments(node.args, descriptor.get("operation"))
            )
        else:
            args = ", ".join(import_call_arguments(self, name, node.args))

        return f"{mapped_name}({args})"

    def mapped_function_name(self, name, args, descriptor=None):
        if descriptor is not None:
            return descriptor["function"]
        if (
            name == "atan"
            and len(args) == 2
            and (name, len(args)) not in self.user_function_arities
            and any(user == "atan" for user, _ in self.user_function_arities)
        ):
            # CrossGL spells GLSL's atan(y, x) the same way; atan2 is Metal's.
            # Keep atan2 only where a program function named atan would claim it.
            return "atan2"
        return self.function_map.get(name, self.format_function_name(name))

    def generate_ray_query_method_call(self, name, args):
        if name == "rayQueryGetIntersectionCandidateAABBOpaqueEXT" and len(args) == 1:
            # CrossGL follows DXR, which asks whether the candidate is non-opaque.
            query = self.generate_expression(args[0])
            return f"(!{query}.CandidateProceduralPrimitiveNonOpaque())"
        if name in self.RAY_QUERY_SIMPLE_METHODS and args:
            query = self.generate_expression(args[0])
            method = self.RAY_QUERY_SIMPLE_METHODS[name]
            method_args = ", ".join(self.generate_expression(arg) for arg in args[1:])
            return f"{query}.{method}({method_args})"

        if name not in self.RAY_QUERY_COMMITTED_METHODS or len(args) < 2:
            return None

        committed = self.ray_query_committed_argument(args[1])
        if committed is None:
            return None

        query = self.generate_expression(args[0])
        candidate_method, committed_method = self.RAY_QUERY_COMMITTED_METHODS[name]
        method = committed_method if committed else candidate_method
        method_args = ", ".join(self.generate_expression(arg) for arg in args[2:])
        call = f"{query}.{method}({method_args})"
        return f"int({call})" if name in GLSL_SIGNED_INDICES else call

    def ray_query_committed_argument(self, arg):
        if isinstance(arg, str):
            value = arg.lower()
        elif isinstance(arg, VariableNode):
            value = str(arg.name).lower()
        elif isinstance(arg, NumberNode):
            value = str(arg.value).lower()
        else:
            value = str(arg).lower()

        if value == "true":
            return True
        if value == "false":
            return False
        return None

    def generate_member_access(self, node):
        legacy_shadow_component = self.legacy_shadow_texture_component_access(node)
        if legacy_shadow_component is not None:
            return legacy_shadow_component

        flattened_member = self.flattened_uniform_block_member(node)
        if flattened_member is not None:
            return flattened_member

        self.mark_structured_element_reference(node.object, through_access=False)
        object_name = ""
        if isinstance(node.object, VariableNode):
            # Geometry and tessellation inputs stay module-scope declarations, as
            # in the variable path above, so their member reads keep the name.
            if self.shader_type in (
                "vertex",
                "fragment",
            ) and any(var.name == node.object.name for var in self.inputs):
                object_name = f"input.{node.object.name}"
            elif self.shader_type in ("vertex",) and any(
                var.name == node.object.name for var in self.outputs
            ):
                object_name = f"output.{node.object.name}"
            else:
                # A member of an anonymous buffer block ('data.length()')
                # names the block instance's member, as in the variable path.
                object_name = (
                    self.anonymous_ssbo_member_reference(node.object.name)
                    or node.object.name
                )
        else:
            object_name = self.generate_postfix_base_expression(node.object)
            if isinstance(node.object, ArrayAccessNode) and node.member == "length":
                object_name = f"({object_name})"

        return f"{object_name}.{node.member}"

    def legacy_shadow_texture_component_access(self, node):
        if node.member not in {"r", "x"}:
            return None
        if not isinstance(node.object, FunctionCallNode):
            return None
        name = self.function_call_name(node.object)
        if name not in self.LEGACY_SHADOW_TEXTURE_COMPARE_FUNCTIONS:
            return None
        return self.generate_function_call(node.object)

    def flattened_uniform_block_member(self, node):
        # Only ``instance.member`` names a block member: in ``instance.m[1].z`` the
        # ``.z`` is a swizzle of ``m[1]``, even when the block also has a member ``z``.
        instance = getattr(node, "object", None)
        if isinstance(instance, VariableNode):
            instance_name = instance.name
        elif isinstance(instance, str):
            instance_name = instance
        else:
            return None
        fields = self.flattened_uniform_block_instances.get(instance_name)
        if fields is None or node.member not in fields:
            return None
        renames = self.flattened_uniform_block_member_renames.get(instance_name, {})
        return declared_name(renames, node.member)

    def generate_array_access(self, node):
        structured_access = self.structured_buffer_access_parts(node)
        if structured_access is not None:
            buffer_expr, index_expr = structured_access
            if id(node) in self.structured_element_references:
                return f"{buffer_expr}[{index_expr}]"
            return f"buffer_load({buffer_expr}, {index_expr})"

        self.mark_structured_element_reference(node.array, through_access=False)
        array = self.generate_postfix_base_expression(node.array)
        index = self.generate_expression(node.index)
        return f"{array}[{index}]"

    # GLSL 4.60 section 8.11: the first argument of these is the memory they update.
    ATOMIC_MEMORY_FUNCTIONS = frozenset(
        {
            "atomicAdd",
            "atomicMin",
            "atomicMax",
            "atomicAnd",
            "atomicOr",
            "atomicXor",
            "atomicExchange",
            "atomicCompSwap",
        }
    )

    def is_structured_buffer_access(self, node):
        if not isinstance(node, ArrayAccessNode):
            return False
        array_expr = node.array
        if isinstance(array_expr, VariableNode):
            return array_expr.name in self.structured_buffer_names
        if isinstance(array_expr, MemberAccessNode):
            base_name = self.block_instance_name(array_expr.object)
            return bool(base_name) and (
                (base_name, array_expr.member)
                in self.structured_buffer_instance_members
            )
        return False

    def mark_structured_element_reference(self, node, *, through_access=True):
        """Write the structured-buffer element ``node`` names, or is a component of, as ``buffer[index]``.

        A converted storage block's element reads as ``buffer_load(buffer, index)``, a value. Where the
        element is storage (an assignment target, an increment's operand, an atomic's memory, an ``out`` or
        ``inout`` argument, the base of a component access), CrossGL's ``buffer[index]`` names it.
        """
        while isinstance(node, (ArrayAccessNode, MemberAccessNode)):
            if self.is_structured_buffer_access(node):
                self.structured_element_references.add(id(node))
                return
            if not through_access:
                return
            node = node.array if isinstance(node, ArrayAccessNode) else node.object

    def mark_structured_reference_arguments(self, name, args):
        args = list(args or [])
        if name in self.ATOMIC_MEMORY_FUNCTIONS and args:
            self.mark_structured_element_reference(args[0])
        for position in self.user_function_reference_parameters.get(
            (name, len(args)), ()
        ):
            self.mark_structured_element_reference(args[position])

    def generate_postfix_base_expression(self, node):
        expression = self.generate_expression(node)
        if isinstance(node, AssignmentNode):
            return f"({expression})"
        return expression

    def structured_buffer_access_parts(self, node):
        if not isinstance(node, ArrayAccessNode):
            return None

        index = self.generate_expression(node.index)
        array_expr = node.array

        if (
            isinstance(array_expr, VariableNode)
            and array_expr.name in self.structured_buffer_names
        ):
            return array_expr.name, index

        if isinstance(array_expr, MemberAccessNode):
            base_name = self.block_instance_name(array_expr.object)
            if (
                base_name
                and (base_name, array_expr.member)
                in self.structured_buffer_instance_members
            ):
                return (
                    self.generate_buffer_receiver_expression(array_expr.object),
                    index,
                )

        return None

    def structured_buffer_length_call(self, node):
        if not isinstance(node, FunctionCallNode) or getattr(node, "args", None):
            return None
        if not isinstance(node.name, MemberAccessNode) or node.name.member != "length":
            return None

        target = node.name.object
        if (
            isinstance(target, VariableNode)
            and target.name in self.structured_buffer_names
        ):
            return target.name
        if isinstance(target, MemberAccessNode):
            base_name = self.block_instance_name(target.object)
            if (
                base_name
                and (base_name, target.member)
                in self.structured_buffer_instance_members
            ):
                return self.generate_buffer_receiver_expression(target.object)
        return None

    def generate_buffer_receiver_expression(self, node):
        if isinstance(node, ArrayAccessNode):
            array = self.generate_buffer_receiver_expression(node.array)
            index = self.generate_expression(node.index)
            return f"{array}[{index}]"
        return self.generate_expression(node)

    def block_instance_name(self, node):
        """The name of a block instance (``buf`` or an element ``bufs[i]``), else ``None``.

        In ``buf.items[3].data`` the ``data`` is a member of a struct element,
        not of the block, even when the block also has a member ``data``.
        """
        while isinstance(node, ArrayAccessNode):
            node = node.array
        if isinstance(node, VariableNode):
            return node.name
        if isinstance(node, str):
            return node
        return None

    def expression_base_name(self, node):
        if isinstance(node, str):
            return node
        if isinstance(node, VariableNode):
            return node.name
        if isinstance(node, ArrayAccessNode):
            return self.expression_base_name(node.array)
        if isinstance(node, MemberAccessNode):
            return self.expression_base_name(node.object)
        return None

    def convert_type(self, type_name):
        if isinstance(type_name, str):
            renamed_type = self.struct_type_renames.get(type_name)
            if renamed_type is not None:
                return renamed_type
        mapped_type = self.type_map.get(type_name)
        if mapped_type is not None:
            return mapped_type
        if isinstance(type_name, str) and "<" in type_name and type_name.endswith(">"):
            base_type, generic_args = type_name.split("<", 1)
            mapped_image_type = self.convert_hlsl_rw_texture_type(
                base_type, generic_args[:-1]
            )
            if mapped_image_type is not None:
                return mapped_image_type
            mapped_base = self.type_map.get(base_type)
            if mapped_base is not None:
                return f"{mapped_base}<{generic_args}"
        return type_name

    def convert_hlsl_rw_texture_type(self, base_type, generic_args):
        mapped_base = self.type_map.get(base_type)
        if mapped_base is None or not mapped_base.startswith("image"):
            return None

        normalized_args = re.sub(r"\s+", " ", generic_args.strip()).lower()
        for prefix in ("unorm ", "snorm "):
            if normalized_args.startswith(prefix):
                normalized_args = normalized_args[len(prefix) :]

        if normalized_args.startswith(("uint", "uvec")):
            return f"u{mapped_base}"
        if normalized_args.startswith(("int", "ivec")):
            return f"i{mapped_base}"
        return mapped_base

    def variable_declaration_type(self, node):
        # GLSL and CrossGL share the matCxR spelling (C columns, R rows).
        return self.convert_type(node.vtype)

    def generate_variable_declaration(
        self,
        node,
        array_before_attributes=False,
        array_on_type=False,
        memory_qualifier_prefix=True,
    ):
        var_type = self.variable_declaration_type(node)
        var_name = node.name
        qualifiers = {str(q).lower() for q in getattr(node, "qualifiers", None) or []}
        has_value = getattr(node, "value", None) is not None
        prefix_parts = []
        if "shared" in qualifiers:
            prefix_parts.append("shared")
        if has_value and (getattr(node, "is_const", False) or "const" in qualifiers):
            prefix_parts.append("const")
        if (
            memory_qualifier_prefix
            and not self._is_resource_type(var_type)
            and "buffer" not in qualifiers
        ):
            for qualifier in (
                "coherent",
                "volatile",
                "restrict",
                "readonly",
                "writeonly",
            ):
                if qualifier in qualifiers:
                    prefix_parts.append(qualifier)
        interface_prefix = self.interface_qualifier_prefix(node)
        if interface_prefix:
            prefix_parts.append(interface_prefix)
        prefix = f"{' '.join(prefix_parts)} " if prefix_parts else ""
        array_suffix = self.array_suffix(node)
        if (
            not array_on_type
            and array_suffix
            and self.array_suffix_requires_type_position(node)
        ):
            array_on_type = True
        if array_on_type and array_suffix:
            var_type = f"{var_type}{array_suffix}"
            array_suffix = ""
        attributes = (
            self.variable_layout_attribute_suffix(node)
            + self.image_resource_attribute_suffix(node)
            + self.variable_qualifier_attribute_suffix(
                node,
                excluded_qualifiers=(
                    set(self.VULKAN_MEMORY_MODEL_QUALIFIER_ATTRIBUTES)
                    if self._is_resource_type(var_type)
                    else set()
                ),
            )
        )
        declarator = (
            f"{var_name}{array_suffix}{attributes}"
            if array_before_attributes
            else f"{var_name}{attributes}{array_suffix}"
        )

        if has_value:
            value = self.generate_expression(node.value)
            return f"{prefix}{var_type} {declarator} = {value}"

        return f"{prefix}{var_type} {declarator}"

    def generate_switch_statement(self, node):
        expression = self.generate_expression(node.expression)
        result = f"switch ({expression}) {{\n"

        for value, statements in ordered_switch_clauses(node):
            label = (
                "default"
                if value is None
                else f"case {self.generate_expression(value)}"
            )
            result += self.indent() + f"{label}:\n"

            self.increase_indent()
            for statement in statements:
                result += self.indent() + self.generate_statement(statement) + "\n"
            self.decrease_indent()

        result += self.indent() + "}"
        return result
