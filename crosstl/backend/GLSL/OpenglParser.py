"""Parser for GLSL source AST construction."""

import re

from crosstl.translator.loop_controls import hinted_loop, words_loop_attribute
from crosstl.translator.refusals import OpenGLSyntaxError

from ..switch_clauses import record_default_position
from .atomic_counter_offsets import AtomicCounterOffsets
from .default_block_layouts import (
    DefaultBlockLayouts,
    member_layouts_with_block_matrix_order,
)
from .interface_block_locations import anonymous_block_member_layouts
from .OpenglAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    CaseNode,
    ContinueNode,
    DiscardNode,
    DoWhileNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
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
    WhileNode,
)

TYPE_TOKENS = {
    "VOID",
    "BOOL",
    "INT",
    "UINT",
    "FLOAT",
    "DOUBLE",
    "VECTOR",
    "MATRIX",
    "SAMPLER2D",
    "SAMPLER3D",
    "SAMPLERCUBE",
    "SAMPLER1D",
    "SAMPLER1DARRAY",
    "SAMPLER1DSHADOW",
    "SAMPLER1DARRAYSHADOW",
    "SAMPLER2DARRAY",
    "SAMPLER2DARRAYSHADOW",
    "SAMPLERCUBEARRAY",
    "SAMPLERCUBEARRAYSHADOW",
    "SAMPLER2DSHADOW",
    "SAMPLER2DRECT",
    "SAMPLER2DRECTSHADOW",
    "SAMPLERBUFFER",
    "SAMPLERCUBESHADOW",
    "SAMPLER2DMS",
    "SAMPLER2DMSARRAY",
    "ISAMPLER1D",
    "ISAMPLER2D",
    "ISAMPLER3D",
    "ISAMPLERCUBE",
    "ISAMPLER1DARRAY",
    "ISAMPLER2DARRAY",
    "ISAMPLERCUBEARRAY",
    "ISAMPLER2DRECT",
    "ISAMPLERBUFFER",
    "ISAMPLER2DMS",
    "ISAMPLER2DMSARRAY",
    "USAMPLER1D",
    "USAMPLER2D",
    "USAMPLER3D",
    "USAMPLERCUBE",
    "USAMPLER1DARRAY",
    "USAMPLER2DARRAY",
    "USAMPLERCUBEARRAY",
    "USAMPLER2DRECT",
    "USAMPLERBUFFER",
    "USAMPLER2DMS",
    "USAMPLER2DMSARRAY",
    "IMAGE1D",
    "IMAGE2D",
    "IMAGE3D",
    "IMAGECUBE",
    "IMAGE1DARRAY",
    "IMAGE2DARRAY",
    "IMAGECUBEARRAY",
    "IMAGE2DRECT",
    "IMAGEBUFFER",
    "IMAGE2DMS",
    "IMAGE2DMSARRAY",
    "IIMAGE1D",
    "IIMAGE2D",
    "IIMAGE3D",
    "IIMAGECUBE",
    "IIMAGE1DARRAY",
    "IIMAGE2DARRAY",
    "IIMAGECUBEARRAY",
    "IIMAGE2DRECT",
    "IIMAGEBUFFER",
    "IIMAGE2DMS",
    "IIMAGE2DMSARRAY",
    "UIMAGE1D",
    "UIMAGE2D",
    "UIMAGE3D",
    "UIMAGECUBE",
    "UIMAGE1DARRAY",
    "UIMAGE2DARRAY",
    "UIMAGECUBEARRAY",
    "UIMAGE2DRECT",
    "UIMAGEBUFFER",
    "UIMAGE2DMS",
    "UIMAGE2DMSARRAY",
    "ATOMIC_UINT",
}

QUALIFIER_TOKENS = {
    "IN",
    "OUT",
    "INOUT",
    "UNIFORM",
    "CONST",
    "ATTRIBUTE",
    "VARYING",
    "BUFFER",
    "SHARED",
    "READONLY",
    "WRITEONLY",
    "COHERENT",
    "VOLATILE",
    "RESTRICT",
    "FLAT",
    "SMOOTH",
    "NOPERSPECTIVE",
    "CENTROID",
    "SAMPLE",
    "PATCH",
    "INVARIANT",
    "PRECISE",
    "SUBROUTINE",
    "LOWP",
    "MEDIUMP",
    "HIGHP",
}

RAY_STORAGE_QUALIFIERS = {
    "rayPayloadEXT",
    "rayPayloadInEXT",
    "hitAttributeEXT",
    "hitObjectAttributeEXT",
    "callableDataEXT",
    "callableDataInEXT",
    "rayPayloadNV",
    "rayPayloadInNV",
    "hitAttributeNV",
    "hitObjectAttributeNV",
    "callableDataNV",
    "callableDataInNV",
}

MESH_STORAGE_QUALIFIERS = {
    "perprimitiveEXT",
    "perprimitiveNV",
    "pervertexEXT",
    "pervertexNV",
    "perviewEXT",
    "perviewNV",
    "taskPayloadSharedEXT",
    "taskPayloadSharedNV",
    "taskNV",
}
MESH_STORAGE_QUALIFIERS_LOWER = {
    qualifier.lower() for qualifier in MESH_STORAGE_QUALIFIERS
}

VULKAN_MEMORY_MODEL_QUALIFIERS = {
    "devicecoherent",
    "workgroupcoherent",
    "subgroupcoherent",
    "queuefamilycoherent",
    "shadercallcoherent",
    "nonprivate",
    "nontemporal",
}

IDENTIFIER_QUALIFIERS = RAY_STORAGE_QUALIFIERS | MESH_STORAGE_QUALIFIERS
IDENTIFIER_QUALIFIERS |= VULKAN_MEMORY_MODEL_QUALIFIERS
IDENTIFIER_QUALIFIERS |= {
    "nonuniformEXT",
    "spirv_by_reference",
    "spirv_literal",
    "tileImageEXT",
}
CONTEXTUAL_QUALIFIERS = {"static"}
DECLARATION_ANNOTATION_PREFIXES = {
    "spirv_decorate",
    "spirv_decorate_id",
    "spirv_decorate_string",
    "spirv_instruction",
    "spirv_storage_class",
}
STANDALONE_DECLARATION_ANNOTATIONS = {"spirv_execution_mode"}
TYPE_ANNOTATION_NAMES = {"spirv_type"}
TEMPLATE_TYPE_NAMES = {"vector"}
TEMPLATE_DECLARATION_TYPE_NAMES = {
    "coopmat",
    "coopvecNV",
    "fcoopmatNV",
    "icoopmatNV",
    "ucoopmatNV",
}
EXPLICIT_ARITHMETIC_TYPE_RE = re.compile(
    r"^(?:"
    r"(?:float|int|uint)(?:8|16|32|64)_t|"
    r"(?:f|i|u)(?:8|16|32|64)vec[234]|"
    r"f(?:16|32|64)mat[234](?:x[234])?|"
    r"dmat[234](?:x[234])?"
    r")$"
)

NAME_TOKENS = {"IDENTIFIER", "SAMPLE", "BUFFER", "PATCH", "PRECISE"}
CONTEXTUAL_NAME_TOKENS = (
    TYPE_TOKENS
    | {
        "CENTROID",
        "FLAT",
        "HIGHP",
        "LAYOUT",
        "LOWP",
        "MEDIUMP",
        "NOPERSPECTIVE",
        "PRECISION",
        "SMOOTH",
    }
) - {"VOID"}
BRACKETED_STAGE_MARKERS = {
    "vertex",
    "fragment",
    "compute",
    "geometry",
    "tessellation_control",
    "tessellation_evaluation",
}
GODOT_METADATA_SECTION_MARKERS = {"versions", "modes", "specializations"}

ASSIGNMENT_TOKENS = {
    "EQUALS": "=",
    "PLUS_EQUALS": "+=",
    "MINUS_EQUALS": "-=",
    "MULTIPLY_EQUALS": "*=",
    "DIVIDE_EQUALS": "/=",
    "MOD_EQUALS": "%=",
    "ASSIGN_AND": "&=",
    "ASSIGN_OR": "|=",
    "ASSIGN_XOR": "^=",
    "ASSIGN_SHIFT_LEFT": "<<=",
    "ASSIGN_SHIFT_RIGHT": ">>=",
}

AUTO_SHADER_TYPES = {None, "", "auto", "infer", "inferred"}
PRAGMA_SHADER_STAGE_TYPES = {
    "vertex": "vertex",
    "vert": "vertex",
    "fragment": "fragment",
    "frag": "fragment",
    "compute": "compute",
    "comp": "compute",
    "geometry": "geometry",
    "geom": "geometry",
    "tesscontrol": "tessellation_control",
    "tesc": "tessellation_control",
    "tessellation_control": "tessellation_control",
    "tesseval": "tessellation_evaluation",
    "tese": "tessellation_evaluation",
    "tessellation_evaluation": "tessellation_evaluation",
    "mesh": "mesh",
    "task": "task",
    "rgen": "ray_generation",
    "raygen": "ray_generation",
    "ray_generation": "ray_generation",
    "rint": "ray_intersection",
    "intersection": "ray_intersection",
    "ray_intersection": "ray_intersection",
    "rahit": "ray_any_hit",
    "anyhit": "ray_any_hit",
    "any_hit": "ray_any_hit",
    "ray_any_hit": "ray_any_hit",
    "rchit": "ray_closest_hit",
    "closesthit": "ray_closest_hit",
    "closest_hit": "ray_closest_hit",
    "ray_closest_hit": "ray_closest_hit",
    "rmiss": "ray_miss",
    "miss": "ray_miss",
    "ray_miss": "ray_miss",
    "rcall": "ray_callable",
    "callable": "ray_callable",
    "ray_callable": "ray_callable",
}
COMPUTE_LAYOUT_QUALIFIERS = {
    "local_size_x",
    "local_size_y",
    "local_size_z",
    "local_size_x_id",
    "local_size_y_id",
    "local_size_z_id",
}
COMPUTE_BUILTINS = {
    "gl_NumWorkGroups",
    "gl_WorkGroupID",
    "gl_LocalInvocationID",
    "gl_GlobalInvocationID",
    "gl_LocalInvocationIndex",
    "gl_WorkGroupSize",
}
TESS_CONTROL_LAYOUT_QUALIFIERS = {"vertices"}
TESS_CONTROL_BUILTINS = {
    "gl_InvocationID",
    "gl_TessLevelOuter",
    "gl_TessLevelInner",
}
TESS_EVALUATION_LAYOUT_QUALIFIERS = {
    "quads",
    "isolines",
    "equal_spacing",
    "fractional_odd_spacing",
    "fractional_even_spacing",
    "cw",
    "ccw",
    "point_mode",
}
TESS_EVALUATION_BUILTINS = {"gl_TessCoord", "gl_PatchVerticesIn"}
GEOMETRY_INPUT_LAYOUT_QUALIFIERS = {
    "points",
    "lines",
    "lines_adjacency",
    "triangles",
    "triangles_adjacency",
    "invocations",
}
GEOMETRY_OUTPUT_LAYOUT_QUALIFIERS = {
    "points",
    "line_strip",
    "triangle_strip",
    "max_vertices",
}
HLSL_GEOMETRY_PARAMETER_QUALIFIERS = {
    "point",
    "line",
    "triangle",
    "lineadj",
    "triangleadj",
}
GEOMETRY_BUILTINS = {
    "EmitVertex",
    "EndPrimitive",
    "EmitStreamVertex",
    "EndStreamPrimitive",
    "gl_PrimitiveIDIn",
}
FRAGMENT_LAYOUT_QUALIFIERS = {
    "early_and_late_fragment_tests",
    "early_fragment_tests",
    "post_depth_coverage",
    "depth_any",
    "depth_greater",
    "depth_less",
    "depth_unchanged",
}
FRAGMENT_BUILTINS = {
    "gl_BaryCoordEXT",
    "gl_BaryCoordNoPerspEXT",
    "gl_FragCoord",
    "gl_FragColor",
    "gl_FragDepth",
    "gl_FragStencilRefARB",
    "gl_FragStencilRefEXT",
    "gl_FrontFacing",
    "gl_HelperInvocation",
    "gl_PointCoord",
    "gl_FragSizeEXT",
    "gl_FragInvocationCountEXT",
    "gl_SampleID",
    "gl_SamplePosition",
    "gl_SampleMask",
    "gl_SampleMaskIn",
}
FRAGMENT_OUTPUT_LAYOUT_QUALIFIERS = {"location", "index", "component"}
FRAGMENT_OUTPUT_TYPES = {
    "float",
    "double",
    "int",
    "uint",
    "bool",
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
    "dvec2",
    "dvec3",
    "dvec4",
}
VERTEX_BUILTINS = {
    "gl_VertexID",
    "gl_InstanceID",
    "gl_VertexIndex",
    "gl_InstanceIndex",
    "gl_BaseVertex",
    "gl_BaseInstance",
    "gl_DrawID",
}
TRANSFORM_FEEDBACK_DEFAULT_LAYOUT_KEYS = {"xfb_buffer", "xfb_stride"}
TRANSFORM_FEEDBACK_LAYOUT_KEYS = TRANSFORM_FEEDBACK_DEFAULT_LAYOUT_KEYS | {"xfb_offset"}
FRAGMENT_INVOCATION_DENSITY_EXTENSION = "GL_EXT_fragment_invocation_density"
FRAGMENT_INVOCATION_DENSITY_BUILTIN = "gl_FragSizeEXT"
FRAGMENT_INVOCATION_DENSITY_CAPABILITIES = (
    "glsl.extension.GL_EXT_fragment_invocation_density",
    "glsl.builtin.gl_FragSizeEXT",
)


class UnsupportedGLSLFeatureError(ValueError):
    """Raised when the GLSL frontend sees a feature it cannot safely lower."""

    project_diagnostic_code = "project.translate.unsupported-feature"

    def __init__(self, feature, message, *, missing_capabilities=()):
        super().__init__(message)
        self.feature = feature
        self.missing_capabilities = tuple(missing_capabilities)


class GLSLParser:
    """Parse GLSL tokens into the OpenGL backend shader AST."""

    def __init__(self, tokens, shader_type="vertex"):
        self.tokens = tokens or [("EOF", "")]
        self.shader_type = shader_type
        self.should_infer_shader_type = self.is_auto_shader_type(shader_type)
        self.stage_marker_shader_type = None
        self.index = 0
        self.current_token = self.tokens[self.index]
        self.anonymous_struct_count = 0
        self.known_type_names = set()
        self.subroutine_uniform_names = self.declared_subroutine_uniforms(self.tokens)
        self.struct_member_type_names = {}
        self.current_xfb_output_buffer = None
        self.xfb_output_stride_by_buffer = {}
        self.current_output_stream = None
        self.default_block_layouts = DefaultBlockLayouts()

    def is_auto_shader_type(self, shader_type):
        return shader_type in AUTO_SHADER_TYPES

    def advance(self):
        self.index += 1
        if self.index < len(self.tokens):
            self.current_token = self.tokens[self.index]
        else:
            self.current_token = ("EOF", "")

    def eat(self, token_type):
        # The end of input is never consumed: a construct that reads past it is unterminated.
        if token_type == "EOF" and self.current_token[0] == "EOF":
            raise OpenGLSyntaxError("Unexpected end of input")
        if self.current_token[0] == token_type:
            self.advance()
        else:
            raise OpenGLSyntaxError(
                f"Expected {token_type}, got {self.current_token[0]} ({self.current_token[1]})"
            )

    def peek(self, offset=1):
        idx = self.index + offset
        if idx < len(self.tokens):
            return self.tokens[idx]
        return ("EOF", "")

    def peek_non_newline(self, offset=1):
        idx = self.index + offset
        while idx < len(self.tokens) and self.tokens[idx][0] == "NEWLINE":
            idx += 1
        if idx < len(self.tokens):
            return self.tokens[idx]
        return ("EOF", "")

    def skip_newlines(self):
        while self.current_token[0] == "NEWLINE":
            self.advance()

    def parse(self):
        shader = self.parse_shader()
        if self.current_token[0] != "EOF":
            self.eat("EOF")
        return shader

    def parse_shader(self):
        io_variables = []
        uniforms = []
        constants = []
        global_variables = []
        functions = []
        structs = []
        preprocessor = []
        layouts = []
        counter_offsets = AtomicCounterOffsets()

        while self.current_token[0] != "EOF":
            self.skip_newlines()
            self.skip_statement_attributes()
            self.skip_newlines()
            if self.current_token[0] == "EOF":
                break

            if self.is_bracketed_stage_marker():
                self.handle_stage_marker(self.bracketed_stage_marker_name())
                continue

            if self.is_godot_metadata_section_marker():
                self.skip_godot_metadata_section()
                continue

            if self.is_hash_bracketed_stage_marker():
                self.handle_stage_marker(self.hash_bracketed_marker_name())
                continue

            if self.current_token[0] == "HASH":
                preprocessor.append(self.parse_preprocessor())
                continue

            if self.current_token[0] == "PRECISION":
                precision_stmt = self.parse_precision_statement()
                if precision_stmt:
                    preprocessor.append(precision_stmt)
                continue

            if self.is_standalone_declaration_annotation():
                self.skip_standalone_declaration_annotation()
                continue

            if self.current_token[0] == "STRUCT":
                struct_node, extra_vars = self.parse_struct()
                self.append_struct_with_nested(structs, struct_node)
                for var in extra_vars:
                    global_variables.append(var)
                continue

            qualifiers, layout = self.parse_declaration_prefix()

            if layout is not None and self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
                block_interface = self.default_block_layouts.default_interface(
                    qualifiers, layout
                )
                if block_interface is not None:
                    self.default_block_layouts.declare(block_interface, layout)
                    continue
                layout = self.consume_standalone_xfb_output_layout(qualifiers, layout)
                if layout is not None:
                    layouts.append({"layout": layout, "qualifiers": qualifiers})
                continue

            if self.is_type_only_layout_declaration_start(qualifiers, layout):
                layouts.append(
                    self.parse_type_only_layout_declaration(qualifiers, layout)
                )
                counter_offsets.default(layouts[-1])
                continue

            if self.is_qualifier_only_declaration_start(qualifiers, layout):
                global_variables.extend(
                    self.parse_qualifier_only_declarations(qualifiers, layout)
                )
                continue

            if self.is_hlsl_cbuffer_block_start():
                struct_node, block_vars = self.parse_hlsl_cbuffer_block(
                    qualifiers, layout
                )
                self.append_struct_with_nested(structs, struct_node)
                self.append_interface_block_vars(
                    block_vars, uniforms, io_variables, global_variables
                )
                continue

            if (
                self.current_token[0] == "IDENTIFIER"
                and self.peek_non_newline()[0] == "LBRACE"
            ):
                struct_node, block_vars = self.parse_interface_block(qualifiers, layout)
                self.append_struct_with_nested(structs, struct_node)
                self.append_interface_block_vars(
                    block_vars, uniforms, io_variables, global_variables
                )
                continue

            if self.is_extension_interface_block_start():
                qualifiers.append(self.current_token[1])
                self.eat("IDENTIFIER")
                struct_node, block_vars = self.parse_interface_block(qualifiers, layout)
                self.append_struct_with_nested(structs, struct_node)
                self.append_interface_block_vars(
                    block_vars, uniforms, io_variables, global_variables
                )
                continue

            if self.current_token[0] == "STRUCT":
                struct_node, extra_vars = self.parse_struct(
                    qualifiers=qualifiers, layout=layout
                )
                self.append_struct_with_nested(structs, struct_node)
                for var in extra_vars:
                    lowered = {q.lower() for q in var.qualifiers or []}
                    if "uniform" in lowered:
                        uniforms.append(var)
                    elif "const" in lowered:
                        constants.append(var)
                    elif self.is_io_qualifier_set(lowered):
                        io_variables.append(var)
                    else:
                        global_variables.append(var)
                continue

            if (
                self.current_token[0] in TYPE_TOKENS
                or self.current_token[0] == "IDENTIFIER"
            ):
                type_name = self.parse_type()
                self.skip_newlines()
                type_array_sizes = []
                if self.current_token[0] == "LBRACKET":
                    type_array_sizes = self.parse_array_suffixes()
                    self.skip_newlines()

                if (
                    self.current_token[0] == "IDENTIFIER"
                    and self.peek_non_newline()[0] == "LPAREN"
                ):
                    function = self.parse_function(
                        self.type_name_with_array_suffixes(type_name, type_array_sizes),
                        qualifiers=qualifiers,
                        layout=layout,
                    )
                    functions.append(function)
                    continue

                declarations = self.parse_variable_declarations(
                    type_name,
                    qualifiers=qualifiers,
                    layout=layout,
                    type_array_sizes=type_array_sizes,
                )

                for var in declarations:
                    lowered = {q.lower() for q in var.qualifiers or []}
                    if "uniform" in lowered:
                        counter_offsets.place(var)
                        uniforms.append(var)
                    elif "const" in lowered:
                        constants.append(var)
                    elif self.is_io_qualifier_set(lowered):
                        io_variables.append(var)
                    else:
                        global_variables.append(var)
                continue

            self.advance()

        shader = ShaderNode(
            functions=functions,
            structs=structs,
            global_variables=global_variables,
            uniforms=uniforms,
            io_variables=io_variables,
            constant=constants,
            shader_type=self.shader_type,
            preprocessor=preprocessor,
            layouts=layouts,
        )
        if self.should_infer_shader_type:
            inferred_shader_type = (
                self.stage_marker_shader_type or self.infer_shader_type(shader)
            )
            shader.shader_type = inferred_shader_type
            self.shader_type = inferred_shader_type
            self.apply_main_shader_type(shader, inferred_shader_type)
        return shader

    def append_struct_with_nested(self, structs, struct_node):
        structs.extend(getattr(struct_node, "nested_structs", []) or [])
        structs.append(struct_node)

    def struct_nodes_with_nested(self, struct_node):
        nodes = list(getattr(struct_node, "nested_structs", []) or [])
        nodes.append(struct_node)
        return nodes

    def apply_main_shader_type(self, shader, shader_type):
        for function in shader.functions:
            if function.name != "main":
                continue
            qualifiers = [
                qualifier
                for qualifier in function.qualifiers
                if not self.is_auto_shader_type(qualifier)
            ]
            if shader_type not in qualifiers:
                qualifiers.append(shader_type)
            function.qualifiers = qualifiers

    def infer_shader_type(self, shader):
        pragma_shader_type = self.infer_shader_type_from_pragmas(
            getattr(shader, "preprocessor", []) or []
        )
        if pragma_shader_type:
            return pragma_shader_type

        layout_shader_type = self.infer_shader_type_from_layouts(
            getattr(shader, "layouts", []) or []
        )
        if layout_shader_type:
            return layout_shader_type

        if self.has_shadertoy_main_image(shader):
            return "fragment"

        identifiers = self.collect_shader_identifiers(shader)
        if identifiers & COMPUTE_BUILTINS:
            return "compute"
        if identifiers & TESS_EVALUATION_BUILTINS:
            return "tessellation_evaluation"
        if identifiers & TESS_CONTROL_BUILTINS:
            return "tessellation_control"
        if identifiers & GEOMETRY_BUILTINS:
            return "geometry"
        if identifiers & FRAGMENT_BUILTINS:
            return "fragment"
        if identifiers & VERTEX_BUILTINS or "gl_Position" in identifiers:
            return "vertex"

        io_shader_type = self.infer_shader_type_from_io_variables(shader)
        if io_shader_type:
            return io_shader_type
        return "vertex"

    def infer_shader_type_from_pragmas(self, preprocessor):
        for directive in preprocessor:
            match = re.match(
                r"#\s*pragma\s+shader_stage\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
                str(directive),
            )
            if match:
                shader_type = PRAGMA_SHADER_STAGE_TYPES.get(match.group(1).lower())
                if shader_type:
                    return shader_type
        return None

    def has_shadertoy_main_image(self, shader):
        for function in getattr(shader, "functions", []) or []:
            if getattr(function, "name", None) == "mainImage":
                return True
        return False

    def infer_shader_type_from_layouts(self, layouts):
        saw_geometry_input_layout = False
        for layout_entry in layouts:
            layout = layout_entry.get("layout") or {}
            keys = {str(key).lower() for key in layout}
            qualifiers = {
                str(qualifier).lower()
                for qualifier in layout_entry.get("qualifiers", []) or []
            }

            if keys & COMPUTE_LAYOUT_QUALIFIERS:
                return "compute"
            if "out" in qualifiers and keys & TESS_CONTROL_LAYOUT_QUALIFIERS:
                return "tessellation_control"
            if keys & TESS_EVALUATION_LAYOUT_QUALIFIERS:
                return "tessellation_evaluation"
            if "out" in qualifiers and keys & GEOMETRY_OUTPUT_LAYOUT_QUALIFIERS:
                return "geometry"
            if "in" in qualifiers and keys & GEOMETRY_INPUT_LAYOUT_QUALIFIERS:
                saw_geometry_input_layout = True
            if keys & FRAGMENT_LAYOUT_QUALIFIERS:
                return "fragment"

        if saw_geometry_input_layout:
            return "geometry"
        return None

    def infer_shader_type_from_io_variables(self, shader):
        for var in getattr(shader, "io_variables", []) or []:
            if self.is_fragment_output_candidate(var):
                return "fragment"
        return None

    def is_fragment_output_candidate(self, var):
        qualifiers = {str(qualifier).lower() for qualifier in var.qualifiers or []}
        if "out" not in qualifiers:
            return False
        if qualifiers & (MESH_STORAGE_QUALIFIERS_LOWER | {"patch"}):
            return False

        layout = getattr(var, "layout", None) or {}
        layout_keys = {str(key).lower() for key in layout}
        if any(key.startswith("blend_support") for key in layout_keys):
            return True
        if not layout_keys & FRAGMENT_OUTPUT_LAYOUT_QUALIFIERS:
            return False

        vtype = str(getattr(var, "vtype", "")).lower()
        return vtype in FRAGMENT_OUTPUT_TYPES

    def collect_shader_identifiers(self, shader):
        identifiers = set()
        visited = set()

        def visit(value):
            if value is None or isinstance(value, (str, int, float, bool)):
                return
            value_id = id(value)
            if value_id in visited:
                return
            visited.add(value_id)

            if isinstance(value, VariableNode):
                identifiers.add(value.name)
            elif isinstance(value, FunctionCallNode):
                visit(value.name)

            if isinstance(value, dict):
                for item in value.values():
                    visit(item)
                return
            if isinstance(value, (list, tuple, set)):
                for item in value:
                    visit(item)
                return
            if hasattr(value, "__dict__"):
                for item in vars(value).values():
                    visit(item)

        visit(shader)
        return identifiers

    def append_interface_block_vars(
        self, block_vars, uniforms, io_variables, global_variables
    ):
        for var in block_vars:
            lowered = {q.lower() for q in var.qualifiers or []}
            if "uniform" in lowered:
                uniforms.append(var)
            elif self.is_io_qualifier_set(lowered):
                io_variables.append(var)
            else:
                global_variables.append(var)

    def is_io_qualifier_set(self, qualifiers):
        return bool({"in", "out", "inout", "attribute", "varying"} & set(qualifiers))

    def layout_value_key(self, value):
        if isinstance(value, NumberNode):
            return value.value
        if isinstance(value, VariableNode) and not value.vtype:
            return value.name
        return str(value)

    def pop_layout_key(self, layout, key_name):
        for key in list(layout):
            if str(key).lower() == key_name:
                return layout.pop(key)
        return None

    def get_layout_key(self, layout, key_name):
        for key, value in (layout or {}).items():
            if str(key).lower() == key_name:
                return value
        return None

    def layout_keys_lower(self, layout):
        return {str(key).lower() for key in layout or {}}

    def has_out_qualifier(self, qualifiers):
        return "out" in {str(qualifier).lower() for qualifier in qualifiers or []}

    def consume_standalone_xfb_output_layout(self, qualifiers, layout):
        if not self.has_out_qualifier(qualifiers):
            return layout

        stream = self.get_layout_key(layout, "stream")
        if stream is not None:
            self.current_output_stream = stream

        remaining = dict(layout)
        xfb_buffer = self.pop_layout_key(remaining, "xfb_buffer")
        if xfb_buffer is not None:
            self.current_xfb_output_buffer = xfb_buffer

        xfb_stride = self.pop_layout_key(remaining, "xfb_stride")
        if xfb_stride is not None:
            if self.current_xfb_output_buffer is None:
                self.current_xfb_output_buffer = "0"
            self.xfb_output_stride_by_buffer[
                self.layout_value_key(self.current_xfb_output_buffer)
            ] = xfb_stride

        return remaining or None

    def output_layout_with_xfb_defaults(self, qualifiers, layout):
        if not layout or not self.has_out_qualifier(qualifiers):
            return layout

        layout_keys = self.layout_keys_lower(layout)
        if not layout_keys & TRANSFORM_FEEDBACK_LAYOUT_KEYS:
            return layout

        merged = dict(layout)
        xfb_buffer = self.get_layout_key(merged, "xfb_buffer")
        if xfb_buffer is None and (
            "xfb_offset" in layout_keys or "xfb_stride" in layout_keys
        ):
            xfb_buffer = self.current_xfb_output_buffer
            if xfb_buffer is not None:
                merged["xfb_buffer"] = xfb_buffer

        if self.get_layout_key(merged, "xfb_stride") is None and xfb_buffer is not None:
            stride = self.xfb_output_stride_by_buffer.get(
                self.layout_value_key(xfb_buffer)
            )
            if stride is not None:
                merged["xfb_stride"] = stride

        return merged

    def output_layout_with_stream_default(self, qualifiers, layout):
        """An output's layout, given the stream that a standalone ``layout(stream = N) out;`` last made the default.

        GLSL 4.60 section 4.4.2.2: an output declared without a stream belongs to the current default stream.
        Stream 0 is every output's stream unless it names another, so it is not spelled out.
        """
        stream = self.current_output_stream
        if stream is None or not self.has_out_qualifier(qualifiers):
            return layout
        if str(self.layout_value_key(stream)) == "0":
            return layout
        if self.get_layout_key(layout, "stream") is not None:
            return layout
        merged = dict(layout or {})
        merged["stream"] = stream
        return merged

    def apply_variable_io_type(self, var, qualifiers):
        if "inout" in qualifiers:
            var.io_type = "INOUT"
        elif "in" in qualifiers or "attribute" in qualifiers:
            var.io_type = "IN"
        elif "out" in qualifiers:
            var.io_type = "OUT"
        elif "varying" in qualifiers:
            var.io_type = "IN" if self.shader_type == "fragment" else "OUT"

    def is_extension_interface_block_start(self):
        return (
            self.current_token[0] == "IDENTIFIER"
            and str(self.current_token[1]).startswith("__")
            and self.peek_non_newline()[0] == "IDENTIFIER"
            and self.peek_non_newline(2)[0] == "LBRACE"
        )

    def parse_preprocessor(self):
        self.eat("HASH")
        tokens = ["#"]
        while self.current_token[0] not in ("NEWLINE", "EOF"):
            tokens.append(self.current_token[1])
            self.advance()
        if self.current_token[0] == "NEWLINE":
            self.advance()
        if len(tokens) > 1:
            directive = "#" + " ".join(tokens[1:]).strip()
            self.reject_unsupported_preprocessor_directive(directive)
            return directive
        return "#"

    def reject_unsupported_preprocessor_directive(self, directive):
        return

    def is_fragment_invocation_density_extension_directive(self, directive):
        match = re.match(
            r"#\s*extension\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(\w+)",
            str(directive),
        )
        if not match:
            return False
        extension, behavior = match.groups()
        return extension == FRAGMENT_INVOCATION_DENSITY_EXTENSION and behavior in {
            "require",
            "enable",
        }

    def raise_unsupported_fragment_invocation_density(self, feature):
        raise UnsupportedGLSLFeatureError(
            feature,
            (
                "Unsupported GLSL fragment invocation density feature "
                f"'{feature}': CrossTL does not lower "
                f"{FRAGMENT_INVOCATION_DENSITY_EXTENSION} or "
                f"{FRAGMENT_INVOCATION_DENSITY_BUILTIN} for target backends yet."
            ),
            missing_capabilities=FRAGMENT_INVOCATION_DENSITY_CAPABILITIES,
        )

    def parse_precision_statement(self):
        parts = [self.current_token[1]]
        self.eat("PRECISION")
        while self.current_token[0] != "SEMICOLON" and self.current_token[0] != "EOF":
            parts.append(self.current_token[1])
            self.advance()
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        return " ".join(parts).strip() + ";"

    def is_bracketed_stage_marker(self):
        return (
            self.current_token[0] == "LBRACKET"
            and self.peek_non_newline()[0] == "IDENTIFIER"
            and self.peek_non_newline()[1] in BRACKETED_STAGE_MARKERS
            and self.peek_non_newline(2)[0] == "RBRACKET"
        )

    def bracketed_stage_marker_name(self):
        if self.is_bracketed_stage_marker():
            return self.peek_non_newline()[1]
        return None

    def skip_bracketed_stage_marker(self):
        self.eat("LBRACKET")
        self.eat("IDENTIFIER")
        self.eat("RBRACKET")

    def hash_bracketed_marker_name(self):
        if (
            self.current_token[0] == "HASH"
            and self.peek()[0] == "LBRACKET"
            and self.peek(2)[0] == "IDENTIFIER"
            and self.peek(3)[0] == "RBRACKET"
        ):
            return self.peek(2)[1]
        return None

    def is_hash_bracketed_stage_marker(self):
        return self.hash_bracketed_marker_name() in BRACKETED_STAGE_MARKERS

    def is_godot_metadata_section_marker(self):
        return self.hash_bracketed_marker_name() in GODOT_METADATA_SECTION_MARKERS

    def skip_hash_bracketed_marker(self):
        self.eat("HASH")
        self.eat("LBRACKET")
        self.eat("IDENTIFIER")
        self.eat("RBRACKET")

    def handle_stage_marker(self, shader_type):
        if self.current_token[0] == "HASH":
            self.skip_hash_bracketed_marker()
        else:
            self.skip_bracketed_stage_marker()

        if not shader_type:
            return

        if self.should_infer_shader_type and self.stage_marker_shader_type is None:
            self.stage_marker_shader_type = shader_type

        selected_stage = (
            self.stage_marker_shader_type
            if self.should_infer_shader_type
            else self.shader_type
        )
        if selected_stage and shader_type != selected_stage:
            self.skip_inactive_stage_section()

    def skip_inactive_stage_section(self):
        while self.current_token[0] != "EOF":
            self.skip_newlines()
            if (
                self.is_bracketed_stage_marker()
                or self.is_hash_bracketed_stage_marker()
                or self.is_godot_metadata_section_marker()
            ):
                return
            self.advance()

    def skip_godot_metadata_section(self):
        self.skip_hash_bracketed_marker()
        while self.current_token[0] != "EOF":
            self.skip_newlines()
            if self.is_hash_bracketed_stage_marker():
                return
            if self.is_godot_metadata_section_marker():
                self.skip_hash_bracketed_marker()
                continue
            self.advance()

    def parse_layout_qualifier(self):
        qualifiers = {}
        self.eat("LAYOUT")
        self.skip_newlines()
        self.eat("LPAREN")
        self.skip_newlines()
        while self.current_token[0] != "RPAREN":
            if self.current_token[0] in ("IDENTIFIER", "IN", "OUT") or (
                self.current_token[0] in QUALIFIER_TOKENS
            ):
                key = self.current_token[1]
                self.advance()
                self.skip_newlines()
                value = None
                if self.current_token[0] == "EQUALS":
                    self.eat("EQUALS")
                    self.skip_newlines()
                    value = self.parse_layout_value()
                    self.skip_newlines()
                qualifiers[key] = value
            else:
                raise OpenGLSyntaxError(
                    f"Unexpected token in layout qualifier: {self.current_token}"
                )
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
                self.skip_newlines()
        self.eat("RPAREN")
        return qualifiers

    def merge_layout_qualifiers(self, layout, new_layout):
        if layout is None:
            return dict(new_layout)
        merged = dict(layout)
        merged.update(new_layout)
        return merged

    def parse_declaration_prefix(self):
        qualifiers = []
        layout = None

        while True:
            consumed = False
            while self.skip_attribute_list_if_present():
                self.skip_newlines()
                consumed = True

            while self.is_macro_declaration_prefix():
                self.skip_macro_declaration_prefix()
                self.skip_newlines()
                consumed = True

            while self.current_token[0] == "LAYOUT":
                layout = self.merge_layout_qualifiers(
                    layout, self.parse_layout_qualifier()
                )
                self.skip_newlines()
                consumed = True

            parsed_qualifiers = self.parse_qualifiers()
            if parsed_qualifiers:
                qualifiers.extend(parsed_qualifiers)
                self.skip_newlines()
                consumed = True
                continue

            if not consumed:
                break

        return qualifiers, layout

    def is_standalone_declaration_annotation(self):
        if (
            self.current_token[0] != "IDENTIFIER"
            or self.current_token[1] not in STANDALONE_DECLARATION_ANNOTATIONS
            or self.peek()[0] != "LPAREN"
        ):
            return False
        end_index = self.skip_balanced_suffix(self.index + 1, "LPAREN", "RPAREN")
        return self.token_at(self.skip_newline_index(end_index))[0] == "SEMICOLON"

    def skip_standalone_declaration_annotation(self):
        self.eat("IDENTIFIER")
        self.skip_balanced_parentheses()
        self.skip_newlines()
        self.eat("SEMICOLON")

    def is_macro_declaration_prefix(self):
        if self.current_token[0] != "IDENTIFIER":
            return False

        identifier = self.current_token[1]
        if identifier in self.known_type_names:
            return False

        if identifier in DECLARATION_ANNOTATION_PREFIXES:
            if self.peek()[0] != "LPAREN":
                return False
            end_index = self.skip_balanced_suffix(self.index + 1, "LPAREN", "RPAREN")
            next_token = self.token_at(self.skip_newline_index(end_index))
            return self.can_follow_macro_declaration_prefix(next_token)

        if not self.is_uppercase_macro_identifier(identifier):
            return False

        if self.peek()[0] == "LPAREN":
            end_index = self.skip_balanced_suffix(self.index + 1, "LPAREN", "RPAREN")
            next_token = self.token_at(self.skip_newline_index(end_index))
            return self.can_follow_macro_declaration_prefix(next_token)

        return self.can_follow_macro_declaration_prefix(self.peek_non_newline())

    def can_follow_macro_declaration_prefix(self, token):
        token_type, token_value = token
        if token_type in TYPE_TOKENS or token_type in QUALIFIER_TOKENS | {"LAYOUT"}:
            return True
        if token_type == "IDENTIFIER" and token_value in (
            DECLARATION_ANNOTATION_PREFIXES | TYPE_ANNOTATION_NAMES
        ):
            return True
        if token_type == "IDENTIFIER" and self.is_explicit_arithmetic_type_name(
            token_value
        ):
            return True
        if token_type == "IDENTIFIER" and self.is_uppercase_macro_identifier(
            token_value
        ):
            return True
        return token_type == "IDENTIFIER" and token_value in (
            IDENTIFIER_QUALIFIERS | CONTEXTUAL_QUALIFIERS
        )

    def is_uppercase_macro_identifier(self, value):
        return any(char.isupper() for char in value) and all(
            char.isupper() or char.isdigit() or char == "_" for char in value
        )

    def skip_macro_declaration_prefix(self):
        self.eat("IDENTIFIER")
        if self.current_token[0] == "LPAREN":
            self.skip_balanced_parentheses()

    def skip_balanced_parentheses(self):
        self.eat("LPAREN")
        depth = 1
        while depth:
            if self.current_token[0] == "EOF":
                raise OpenGLSyntaxError("Unterminated macro declaration prefix")
            if self.current_token[0] == "LPAREN":
                depth += 1
            elif self.current_token[0] == "RPAREN":
                depth -= 1
            self.advance()

    def parse_layout_value(self):
        value = self.parse_layout_constant_expression()
        if isinstance(value, NumberNode):
            return value.value
        if isinstance(value, VariableNode) and not value.vtype:
            return value.name
        return value

    def parse_layout_constant_expression(self):
        expr = self.parse_logical_or()
        self.skip_newlines()
        if self.current_token[0] == "QUESTION":
            self.eat("QUESTION")
            true_expr = self.parse_layout_constant_expression()
            self.skip_newlines()
            self.eat("COLON")
            false_expr = self.parse_layout_constant_expression()
            return TernaryOpNode(expr, true_expr, false_expr)
        return expr

    def parse_qualifiers(self):
        qualifiers = []
        while self.current_token[0] in QUALIFIER_TOKENS or (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in IDENTIFIER_QUALIFIERS | CONTEXTUAL_QUALIFIERS
        ):
            if self.current_token[0] == "SUBROUTINE":
                self.advance()
                self.skip_newlines()
                if self.current_token[0] == "LPAREN":
                    self.eat("LPAREN")
                    self.skip_newlines()
                    type_names = []
                    while True:
                        if self.current_token[0] in TYPE_TOKENS:
                            type_names.append(self.current_token[1])
                            self.advance()
                        elif self.current_token[0] == "IDENTIFIER":
                            type_names.append(self.current_token[1])
                            self.advance()
                        else:
                            raise OpenGLSyntaxError(
                                f"Expected subroutine type, got {self.current_token}"
                            )
                        self.skip_newlines()
                        if self.current_token[0] != "COMMA":
                            break
                        self.eat("COMMA")
                        self.skip_newlines()
                    self.eat("RPAREN")
                    qualifiers.append(f"subroutine({', '.join(type_names)})")
                else:
                    qualifiers.append("subroutine")
                continue
            qualifiers.append(self.current_token[1])
            self.advance()
        return qualifiers

    def parse_type(self):
        if self.is_unsigned_int_type_start_at(self.index):
            self.eat("IDENTIFIER")
            self.skip_newlines()
            self.eat("INT")
            return "uint"
        if self.current_token[0] in TYPE_TOKENS:
            type_name = self.current_token[1]
            self.advance()
            return type_name + self.parse_type_template_suffix()
        if (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in TYPE_ANNOTATION_NAMES
            and self.peek()[0] == "LPAREN"
        ):
            type_name = self.current_token[1]
            self.eat("IDENTIFIER")
            self.skip_balanced_parentheses()
            return type_name + self.parse_type_template_suffix()
        if self.current_token[0] == "IDENTIFIER":
            type_name = self.current_token[1]
            self.eat("IDENTIFIER")
            return type_name + self.parse_type_template_suffix()
        raise OpenGLSyntaxError(f"Expected type, got {self.current_token}")

    def is_unsigned_int_type_start_at(self, index):
        index = self.skip_newline_index(index)
        token_type, token_value = self.token_at(index)
        if token_type != "IDENTIFIER" or token_value != "unsigned":
            return False
        next_index = self.skip_newline_index(index + 1)
        return self.token_at(next_index)[0] == "INT"

    def skip_unsigned_int_type_index(self, index):
        if not self.is_unsigned_int_type_start_at(index):
            return index
        index = self.skip_newline_index(index)
        int_index = self.skip_newline_index(index + 1)
        return self.skip_newline_index(int_index + 1)

    def parse_type_template_suffix(self):
        if self.current_token[0] != "LESS_THAN":
            return ""

        self.eat("LESS_THAN")
        parts = []
        angle_depth = 1
        nested_depths = {"LPAREN": 0, "LBRACKET": 0, "LBRACE": 0}
        while angle_depth:
            if self.current_token[0] == "EOF":
                raise OpenGLSyntaxError("Unterminated type template argument list")
            if self.current_token[0] in nested_depths:
                nested_depths[self.current_token[0]] += 1
                parts.append(self.current_token[1])
                self.advance()
                continue
            if self.current_token[0] == "RPAREN" and nested_depths["LPAREN"]:
                nested_depths["LPAREN"] -= 1
                parts.append(self.current_token[1])
                self.advance()
                continue
            if self.current_token[0] == "RBRACKET" and nested_depths["LBRACKET"]:
                nested_depths["LBRACKET"] -= 1
                parts.append(self.current_token[1])
                self.advance()
                continue
            if self.current_token[0] == "RBRACE" and nested_depths["LBRACE"]:
                nested_depths["LBRACE"] -= 1
                parts.append(self.current_token[1])
                self.advance()
                continue

            in_nested_expression = any(nested_depths.values())
            if self.current_token[0] == "LESS_THAN" and not in_nested_expression:
                angle_depth += 1
                parts.append("<")
                self.advance()
                continue
            if self.current_token[0] == "GREATER_THAN" and not in_nested_expression:
                angle_depth -= 1
                if angle_depth == 0:
                    self.advance()
                    break
                parts.append(">")
                self.advance()
                continue
            parts.append(self.current_token[1])
            self.advance()

        return f"<{self.format_type_template_parts(parts)}>"

    def format_type_template_parts(self, parts):
        text = " ".join(str(part) for part in parts)
        return (
            text.replace(" ,", ",")
            .replace(", ", ", ")
            .replace("< ", "<")
            .replace(" >", ">")
        )

    def format_type_array_suffixes(self, array_sizes):
        return "".join(
            f"[{self.format_type_array_size(size)}]" if size is not None else "[]"
            for size in array_sizes
        )

    def format_type_array_size(self, size):
        if isinstance(size, NumberNode):
            return size.value
        if isinstance(size, VariableNode) and not size.vtype:
            return size.name
        if isinstance(size, BinaryOpNode):
            left = self.format_type_array_size(size.left)
            right = self.format_type_array_size(size.right)
            return f"{left} {size.op} {right}"
        if isinstance(size, UnaryOpNode):
            return f"{size.op}{self.format_type_array_size(size.operand)}"
        if isinstance(size, TernaryOpNode):
            condition = self.format_type_array_size(size.condition)
            true_expr = self.format_type_array_size(size.true_expr)
            false_expr = self.format_type_array_size(size.false_expr)
            return f"{condition} ? {true_expr} : {false_expr}"
        if isinstance(size, FunctionCallNode):
            name = self.format_type_array_size(size.name)
            args = ", ".join(self.format_type_array_size(arg) for arg in size.args)
            return f"{name}({args})"
        return str(size)

    def type_name_with_array_suffixes(self, type_name, array_sizes):
        if not array_sizes:
            return type_name
        return f"{type_name}{self.format_type_array_suffixes(array_sizes)}"

    def parse_pointer_declarator_suffix(self):
        suffix = ""
        while self.current_token[0] == "MULTIPLY":
            suffix += "*"
            self.eat("MULTIPLY")
            self.skip_newlines()
        return suffix

    def is_name_token(self):
        return self.is_name_token_at(self.index)

    def is_name_token_at(self, index):
        return self.token_at(index)[0] in NAME_TOKENS | CONTEXTUAL_NAME_TOKENS

    def parse_identifier_name(self, context="identifier"):
        if self.is_name_token():
            name = self.current_token[1]
            self.advance()
            return name
        raise OpenGLSyntaxError(f"Expected {context}, got {self.current_token}")

    def is_declaration_start(self):
        if self.current_token[0] in TYPE_TOKENS or self.is_unsigned_int_type_start_at(
            self.index
        ):
            if self.is_unsigned_int_type_start_at(self.index):
                index = self.skip_unsigned_int_type_index(self.index)
            else:
                index = self.skip_type_template_suffix_index(self.index + 1)
            index = self.skip_array_suffixes_index(index)
            return self.is_name_token_at(index)
        if (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in TYPE_ANNOTATION_NAMES
            and self.peek()[0] == "LPAREN"
        ):
            index = self.skip_balanced_suffix(self.index + 1, "LPAREN", "RPAREN")
            index = self.skip_array_suffixes_index(self.skip_newline_index(index))
            return self.is_name_token_at(index)
        if (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in IDENTIFIER_QUALIFIERS | CONTEXTUAL_QUALIFIERS
        ):
            next_token = self.peek_non_newline()
            return (
                next_token[0] in QUALIFIER_TOKENS | TYPE_TOKENS
                or next_token[0] == "STRUCT"
                or next_token[0] == "IDENTIFIER"
            )
        if self.current_token[0] not in QUALIFIER_TOKENS:
            return False

        index = self.skip_newline_index(self.index)
        while self.token_at(index)[0] in QUALIFIER_TOKENS:
            index = self.skip_newline_index(index + 1)

        if self.token_at(index)[0] == "STRUCT":
            return True
        if self.token_at(index)[0] not in TYPE_TOKENS | {
            "IDENTIFIER"
        } and not self.is_unsigned_int_type_start_at(index):
            return False

        if self.is_unsigned_int_type_start_at(index):
            index = self.skip_unsigned_int_type_index(index)
        else:
            index = self.skip_type_template_suffix_index(index + 1)
        index = self.skip_array_suffixes_index(index)
        return self.is_name_token_at(index)

    def is_constructor_expression_start(self):
        index = self.skip_newline_index(self.index)
        if self.token_at(index)[0] not in TYPE_TOKENS:
            return False
        index = self.skip_type_template_suffix_index(index + 1)
        index = self.skip_array_suffixes_index(index)
        return self.token_at(index)[0] == "LPAREN"

    def parse_variable_declarations(
        self,
        type_name,
        qualifiers=None,
        layout=None,
        consume_semicolon=True,
        type_array_sizes=None,
    ):
        variables = []
        if type_array_sizes is None:
            type_array_sizes = []
            if self.current_token[0] == "LBRACKET":
                type_array_sizes = self.parse_array_suffixes()
        while True:
            self.skip_newlines()
            declarator_type = type_name + self.parse_pointer_declarator_suffix()
            if not self.is_name_token():
                raise OpenGLSyntaxError(
                    f"Expected identifier in declaration, got {self.current_token}"
                )

            name = self.parse_identifier_name()

            array_sizes = self.parse_array_suffixes() + list(type_array_sizes)
            is_array = bool(array_sizes)
            array_size = array_sizes[0] if array_sizes else None

            value = None
            if self.current_token[0] == "EQUALS":
                self.eat("EQUALS")
                value = self.parse_assignment_expression()

            semantic = None
            variable_layout = layout
            if self.current_token[0] == "COLON":
                if self.is_hlsl_register_annotation_start():
                    register_layout = self.parse_hlsl_register_annotation()
                    if register_layout:
                        variable_layout = self.merge_layout_qualifiers(
                            layout, register_layout
                        )
                else:
                    semantic = self.parse_hlsl_semantic()
            variable_layout = self.output_layout_with_xfb_defaults(
                qualifiers, variable_layout
            )
            variable_layout = self.output_layout_with_stream_default(
                qualifiers, variable_layout
            )

            var = VariableNode(
                declarator_type,
                name,
                value=value,
                qualifiers=qualifiers or [],
                array_size=array_size,
                layout=variable_layout,
                is_array=is_array,
                array_sizes=array_sizes,
                semantic=semantic,
            )

            lowered = {q.lower() for q in qualifiers or []}
            self.apply_variable_io_type(var, lowered)
            if "const" in lowered:
                var.is_const = True

            variables.append(var)

            self.skip_newlines()
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
                self.skip_newlines()
                continue
            break

        if consume_semicolon:
            if self.current_token[0] != "SEMICOLON":
                raise OpenGLSyntaxError(
                    f"Expected ';' after declaration, got {self.current_token}"
                )
            self.eat("SEMICOLON")
        return variables

    def parse_array_suffixes(self):
        sizes = []
        while self.current_token[0] == "LBRACKET":
            self.eat("LBRACKET")
            size = None
            if self.current_token[0] != "RBRACKET":
                size = self.parse_expression()
            self.eat("RBRACKET")
            sizes.append(size)
        return sizes

    def parse_struct(self, qualifiers=None, layout=None):
        declaration_qualifiers = qualifiers or []
        self.eat("STRUCT")
        if self.current_token[0] == "IDENTIFIER":
            name = self.current_token[1]
            self.eat("IDENTIFIER")
        else:
            name = self.next_anonymous_struct_name()
        self.known_type_names.add(name)
        self.skip_newlines()
        self.eat("LBRACE")

        members = []
        nested_structs = []
        while self.current_token[0] != "RBRACE":
            self.skip_newlines()
            if self.current_token[0] == "RBRACE":
                break
            member_qualifiers, member_layout = self.parse_declaration_prefix()
            if self.current_token[0] == "STRUCT":
                nested_struct, member_nodes = self.parse_struct(
                    qualifiers=member_qualifiers,
                    layout=member_layout,
                )
                nested_structs.extend(
                    getattr(nested_struct, "nested_structs", []) or []
                )
                nested_structs.append(nested_struct)
                members.extend(member_nodes)
                continue
            member_type = self.parse_type()
            members.extend(
                self.parse_variable_declarations(
                    member_type,
                    qualifiers=member_qualifiers,
                    layout=member_layout,
                )
            )

        self.eat("RBRACE")
        self.skip_newlines()

        variables = []
        if self.current_token[0] == "IDENTIFIER":
            variables = self.parse_variable_declarations(
                name, qualifiers=declaration_qualifiers, layout=layout
            )
        else:
            self.eat("SEMICOLON")

        struct_node = StructNode(name, members)
        struct_node.nested_structs = nested_structs
        self.struct_member_type_names[name] = [
            str(getattr(member, "vtype", "") or "") for member in members
        ]
        return struct_node, variables

    def next_anonymous_struct_name(self):
        name = f"AnonymousStruct{self.anonymous_struct_count}"
        self.anonymous_struct_count += 1
        return name

    def is_hlsl_cbuffer_block_start(self):
        return (
            self.current_token[0] == "IDENTIFIER"
            and str(self.current_token[1]).lower() in {"cbuffer", "tbuffer"}
            and self.peek_non_newline()[0] == "IDENTIFIER"
        )

    def parse_hlsl_cbuffer_block(self, qualifiers, layout):
        self.eat("IDENTIFIER")
        cbuffer_qualifiers = list(qualifiers or [])
        if "uniform" not in {qualifier.lower() for qualifier in cbuffer_qualifiers}:
            cbuffer_qualifiers.append("uniform")
        return self.parse_interface_block(cbuffer_qualifiers, layout, hlsl_cbuffer=True)

    def parse_interface_block(self, qualifiers, layout, hlsl_cbuffer=False):
        block_name = self.current_token[1]
        self.eat("IDENTIFIER")
        self.known_type_names.add(block_name)
        self.skip_newlines()
        register_layout = self.parse_hlsl_register_annotation()
        if register_layout:
            layout = self.merge_layout_qualifiers(layout, register_layout)
        layout = self.output_layout_with_xfb_defaults(qualifiers, layout)
        layout = self.output_layout_with_stream_default(qualifiers, layout)
        if not hlsl_cbuffer:
            layout = self.default_block_layouts.block_layout(qualifiers, layout)
        self.skip_newlines()
        self.eat("LBRACE")

        members = []
        nested_structs = []
        while self.current_token[0] != "RBRACE":
            self.skip_newlines()
            if self.current_token[0] == "RBRACE":
                break
            member_qualifiers, member_layout = self.parse_declaration_prefix()
            if self.current_token[0] == "STRUCT":
                nested_struct, member_nodes = self.parse_struct(
                    qualifiers=member_qualifiers,
                    layout=member_layout,
                )
                nested_structs.extend(
                    getattr(nested_struct, "nested_structs", []) or []
                )
                nested_structs.append(nested_struct)
            else:
                member_type = self.parse_type()
                member_nodes = self.parse_variable_declarations(
                    member_type,
                    qualifiers=member_qualifiers,
                    layout=member_layout,
                )
            for member_node in member_nodes:
                member_node.interface_block = block_name
                member_node.interface_member_layout = member_layout
                members.append(member_node)

        self.eat("RBRACE")
        self.skip_newlines()
        if {"uniform", "buffer"} & {
            str(qualifier).lower() for qualifier in qualifiers or []
        }:
            member_layouts = member_layouts_with_block_matrix_order(
                layout,
                members,
                [member.interface_member_layout for member in members],
                self.struct_member_type_names,
            )
            for member, member_layout in zip(members, member_layouts):
                member.interface_member_layout = member_layout

        instance_name = None
        array_size = None
        instance_is_array = False
        if self.current_token[0] == "IDENTIFIER":
            instance_name = self.current_token[1]
            self.eat("IDENTIFIER")
            array_sizes = self.parse_array_suffixes()
            instance_is_array = bool(array_sizes)
            array_size = array_sizes[0] if array_sizes else None
        else:
            array_sizes = []

        self.skip_newlines()
        self.eat("SEMICOLON")

        struct_node = StructNode(block_name, members)
        struct_node.interface_block = True
        struct_node.interface_qualifiers = list(qualifiers or [])
        struct_node.interface_layout = layout
        struct_node.interface_instance_name = instance_name
        struct_node.interface_instance_is_array = instance_is_array
        struct_node.interface_array_size = array_size
        struct_node.interface_array_sizes = array_sizes
        struct_node.nested_structs = nested_structs
        struct_node.hlsl_cbuffer = hlsl_cbuffer
        block_vars = []

        if instance_name:
            block_var = VariableNode(
                block_name,
                instance_name,
                qualifiers=qualifiers,
                array_size=array_size,
                layout=layout,
                array_sizes=array_sizes,
            )
            block_var.interface_block = block_name
            block_var.is_array = instance_is_array
            block_vars.append(block_var)
        elif not self.is_buffer_reference_block(qualifiers, layout):
            member_layouts = anonymous_block_member_layouts(
                block_name, members, qualifiers, layout
            )
            for member, member_layout in zip(members, member_layouts):
                member.qualifiers = list(member.qualifiers or []) + list(
                    qualifiers or []
                )
                member.layout = member_layout
                block_vars.append(member)

        return struct_node, block_vars

    def is_hlsl_register_annotation_start(self):
        if self.current_token[0] != "COLON":
            return False
        index = self.skip_newline_index(self.index + 1)
        if not (
            self.token_at(index)[0] == "IDENTIFIER"
            and str(self.token_at(index)[1]).lower() == "register"
        ):
            return False
        index = self.skip_newline_index(index + 1)
        return self.token_at(index)[0] == "LPAREN"

    def parse_hlsl_register_annotation(self):
        if self.current_token[0] != "COLON":
            return None

        self.eat("COLON")
        if not (
            self.current_token[0] == "IDENTIFIER"
            and str(self.current_token[1]).lower() == "register"
        ):
            raise OpenGLSyntaxError(
                f"Expected register annotation, got {self.current_token}"
            )
        self.eat("IDENTIFIER")
        self.skip_newlines()
        self.eat("LPAREN")
        self.skip_newlines()

        layout = {}
        register_name = self.current_token[1]
        self.advance()
        binding = self.binding_from_hlsl_register(register_name)
        if binding is not None:
            layout["binding"] = binding

        self.skip_newlines()
        while self.current_token[0] == "COMMA":
            self.eat("COMMA")
            self.skip_newlines()
            token_value = self.current_token[1]
            self.advance()
            space = self.space_from_hlsl_register_space(token_value)
            if space is not None:
                layout["set"] = space
            self.skip_newlines()

        self.eat("RPAREN")
        return layout or None

    def binding_from_hlsl_register(self, register_name):
        match = re.match(r"^[A-Za-z]+([0-9]+)$", str(register_name))
        return match.group(1) if match else None

    def space_from_hlsl_register_space(self, space_name):
        match = re.match(r"^space([0-9]+)$", str(space_name), re.IGNORECASE)
        return match.group(1) if match else None

    def parse_hlsl_semantic(self):
        self.eat("COLON")
        self.skip_newlines()
        parts = []
        depth = 0
        while True:
            if self.current_token[0] == "EOF":
                break
            if depth == 0 and self.current_token[0] in (
                "COMMA",
                "SEMICOLON",
                "RPAREN",
                "LBRACE",
                "NEWLINE",
            ):
                break
            if self.current_token[0] == "LPAREN":
                depth += 1
            elif self.current_token[0] == "RPAREN" and depth > 0:
                depth -= 1
            parts.append(str(self.current_token[1]))
            self.advance()
        return " ".join(parts).strip()

    def is_buffer_reference_block(self, qualifiers, layout):
        return bool(layout and "buffer_reference" in layout) and "buffer" in {
            str(qualifier).lower() for qualifier in qualifiers or []
        }

    def parse_function(self, return_type, qualifiers=None, layout=None):
        name = self.current_token[1]
        qualifier = None
        if name == "main" and not self.should_infer_shader_type:
            qualifier = self.shader_type
        self.eat("IDENTIFIER")
        self.skip_newlines()
        params = self.parse_parameters()
        self.skip_newlines()
        self.skip_statement_attributes()
        self.skip_newlines()
        semantic = None
        if self.current_token[0] == "COLON":
            semantic = self.parse_hlsl_semantic()
            self.skip_newlines()

        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            function = FunctionNode(
                return_type,
                name,
                params,
                body=[],
                qualifiers=list(qualifiers or []),
                layout=layout,
                is_prototype=True,
            )
            function.semantic = semantic
            return function

        self.eat("LBRACE")
        body = self.parse_block()
        self.eat("RBRACE")

        function_qualifiers = list(qualifiers or [])
        if qualifier:
            function_qualifiers.append(qualifier)
        function = FunctionNode(
            return_type,
            name,
            params,
            body,
            qualifiers=function_qualifiers,
            layout=layout,
        )
        function.semantic = semantic
        return function

    def parse_parameter_prefix(self):
        qualifiers, layout = self.parse_declaration_prefix()
        if self.shader_type != "geometry" and not self.should_infer_shader_type:
            return qualifiers, layout

        while (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in HLSL_GEOMETRY_PARAMETER_QUALIFIERS
        ):
            qualifiers.append(self.current_token[1])
            self.eat("IDENTIFIER")
            self.skip_newlines()
            trailing_qualifiers, trailing_layout = self.parse_declaration_prefix()
            qualifiers.extend(trailing_qualifiers)
            if trailing_layout:
                layout = self.merge_layout_qualifiers(layout, trailing_layout)

        return qualifiers, layout

    def parse_parameters(self):
        self.eat("LPAREN")
        params = []
        self.skip_newlines()
        if self.current_token[0] == "VOID":
            lookahead = 1
            while self.peek(lookahead)[0] == "NEWLINE":
                lookahead += 1
            if self.peek(lookahead)[0] == "RPAREN":
                self.eat("VOID")
                self.skip_newlines()
                self.eat("RPAREN")
                return params
        if self.current_token[0] != "RPAREN":
            while True:
                self.skip_newlines()
                if self.current_token[0] == "ELLIPSIS":
                    self.eat("ELLIPSIS")
                    params.append(VariableNode("...", "...", is_variadic=True))
                    self.skip_newlines()
                    if self.current_token[0] != "RPAREN":
                        raise OpenGLSyntaxError("GLSL variadic parameter must be last")
                    break

                qualifiers, layout = self.parse_parameter_prefix()
                param_type = self.parse_type()
                type_array_sizes = []
                if self.current_token[0] == "LBRACKET":
                    type_array_sizes = self.parse_array_suffixes()
                param_type += self.parse_pointer_declarator_suffix()

                if self.current_token[0] in ("COMMA", "RPAREN"):
                    param_name = f"_param{len(params)}"
                    array_sizes = type_array_sizes
                else:
                    param_name = self.parse_identifier_name("parameter name")
                    array_sizes = self.parse_array_suffixes() + type_array_sizes

                default_value = None
                if self.current_token[0] == "EQUALS":
                    self.eat("EQUALS")
                    default_value = self.parse_assignment_expression()

                semantic = None
                if self.current_token[0] == "COLON":
                    semantic = self.parse_hlsl_semantic()

                array_size = array_sizes[0] if array_sizes else None

                params.append(
                    VariableNode(
                        param_type,
                        param_name,
                        qualifiers=qualifiers,
                        layout=layout,
                        array_size=array_size,
                        array_sizes=array_sizes,
                        is_array=bool(array_sizes),
                        default_value=default_value,
                        semantic=semantic,
                    )
                )
                if self.current_token[0] == "COMMA":
                    self.eat("COMMA")
                    continue
                break
        self.skip_newlines()
        self.eat("RPAREN")
        return params

    def parse_block(self):
        statements = []
        while self.current_token[0] not in ("RBRACE", "EOF"):
            self.skip_newlines()
            if self.current_token[0] in ("RBRACE", "EOF"):
                break
            stmt = self.parse_statement()
            if isinstance(stmt, list):
                statements.extend(stmt)
            elif stmt is not None:
                statements.append(stmt)
        return statements

    def parse_statement_or_block(self):
        self.skip_newlines()
        if self.current_token[0] == "LBRACE":
            self.eat("LBRACE")
            body = self.parse_block()
            self.eat("RBRACE")
            return body
        stmt = self.parse_statement()
        if stmt is None:
            return []
        if isinstance(stmt, list):
            return stmt
        return [stmt]

    def token_at(self, index):
        if index < len(self.tokens):
            return self.tokens[index]
        return ("EOF", "")

    def skip_newline_index(self, index):
        while self.token_at(index)[0] == "NEWLINE":
            index += 1
        return index

    def skip_balanced_suffix(self, index, open_token, close_token):
        if self.token_at(index)[0] != open_token:
            return index

        depth = 0
        while index < len(self.tokens):
            token_type = self.token_at(index)[0]
            if token_type == open_token:
                depth += 1
            elif token_type == close_token:
                depth -= 1
                if depth == 0:
                    return index + 1
            index += 1
        return index

    def skip_type_template_suffix_index(self, index):
        index = self.skip_newline_index(index)
        if self.token_at(index)[0] != "LESS_THAN":
            return index
        angle_depth = 0
        nested_depths = {"LPAREN": 0, "LBRACKET": 0, "LBRACE": 0}
        while index < len(self.tokens):
            token_type = self.token_at(index)[0]
            if token_type in nested_depths:
                nested_depths[token_type] += 1
            elif token_type == "RPAREN" and nested_depths["LPAREN"]:
                nested_depths["LPAREN"] -= 1
            elif token_type == "RBRACKET" and nested_depths["LBRACKET"]:
                nested_depths["LBRACKET"] -= 1
            elif token_type == "RBRACE" and nested_depths["LBRACE"]:
                nested_depths["LBRACE"] -= 1
            else:
                in_nested_expression = any(nested_depths.values())
                if token_type == "LESS_THAN" and not in_nested_expression:
                    angle_depth += 1
                elif token_type == "GREATER_THAN" and not in_nested_expression:
                    angle_depth -= 1
                    if angle_depth == 0:
                        return index + 1
            index += 1
        return index

    def skip_array_suffixes_index(self, index):
        while True:
            index = self.skip_newline_index(index)
            if self.token_at(index)[0] != "LBRACKET":
                return index
            index = self.skip_balanced_suffix(index, "LBRACKET", "RBRACKET")

    def is_condition_declaration_start(self):
        index = self.skip_newline_index(self.index)

        while True:
            token_type, token_value = self.token_at(index)
            if token_type in QUALIFIER_TOKENS or (
                token_type == "IDENTIFIER"
                and token_value in IDENTIFIER_QUALIFIERS | CONTEXTUAL_QUALIFIERS
            ):
                index = self.skip_newline_index(index + 1)
                continue
            break

        if self.token_at(index)[0] not in TYPE_TOKENS | {
            "IDENTIFIER"
        } and not self.is_unsigned_int_type_start_at(index):
            return False
        if self.is_unsigned_int_type_start_at(index):
            index = self.skip_unsigned_int_type_index(index)
        else:
            index = self.skip_type_template_suffix_index(index + 1)
        index = self.skip_array_suffixes_index(index)

        if not self.is_name_token_at(index):
            return False
        index = self.skip_array_suffixes_index(index + 1)

        return self.token_at(index)[0] == "EQUALS"

    def is_for_init_declaration_start(self):
        index = self.skip_newline_index(self.index)

        while True:
            token_type, token_value = self.token_at(index)
            if token_type in QUALIFIER_TOKENS or (
                token_type == "IDENTIFIER"
                and token_value in IDENTIFIER_QUALIFIERS | CONTEXTUAL_QUALIFIERS
            ):
                index = self.skip_newline_index(index + 1)
                continue
            break

        if self.token_at(index)[0] not in TYPE_TOKENS | {
            "IDENTIFIER"
        } and not self.is_unsigned_int_type_start_at(index):
            return False
        if self.is_unsigned_int_type_start_at(index):
            index = self.skip_unsigned_int_type_index(index)
        else:
            index = self.skip_type_template_suffix_index(index + 1)
        index = self.skip_array_suffixes_index(index)

        if not self.is_name_token_at(index):
            return False
        index = self.skip_array_suffixes_index(index + 1)

        return self.token_at(index)[0] in {"EQUALS", "COMMA", "SEMICOLON"}

    def is_local_function_prototype_start(self):
        index = self.skip_newline_index(self.index)

        while True:
            token_type, token_value = self.token_at(index)
            if token_type in QUALIFIER_TOKENS or (
                token_type == "IDENTIFIER"
                and token_value in IDENTIFIER_QUALIFIERS | CONTEXTUAL_QUALIFIERS
            ):
                index = self.skip_newline_index(index + 1)
                continue
            break

        if self.token_at(index)[0] not in TYPE_TOKENS | {
            "IDENTIFIER"
        } and not self.is_unsigned_int_type_start_at(index):
            return False
        if self.is_unsigned_int_type_start_at(index):
            index = self.skip_unsigned_int_type_index(index)
        else:
            index = self.skip_type_template_suffix_index(index + 1)
        index = self.skip_array_suffixes_index(index)

        if not self.is_name_token_at(index):
            return False
        index = self.skip_newline_index(index + 1)

        if self.token_at(index)[0] != "LPAREN":
            return False
        index = self.skip_balanced_suffix(index, "LPAREN", "RPAREN")
        index = self.skip_newline_index(index)
        return self.token_at(index)[0] == "SEMICOLON"

    def is_custom_type_declaration_start(self):
        if self.current_token[0] != "IDENTIFIER":
            return False

        index = self.skip_newline_index(self.index + 1)
        if (
            self.current_token[1]
            in TEMPLATE_TYPE_NAMES | TEMPLATE_DECLARATION_TYPE_NAMES
            and self.token_at(index)[0] == "LESS_THAN"
        ):
            index = self.skip_type_template_suffix_index(index)

        if self.is_name_token_at(index):
            return True
        if self.token_at(index)[0] != "LBRACKET":
            return False

        index = self.skip_array_suffixes_index(index)
        return self.is_name_token_at(index)

    def is_qualifier_only_declaration_start(self, qualifiers, layout):
        if not qualifiers and layout is None:
            return False

        index = self.skip_newline_index(self.index)
        if not self.is_name_token_at(index):
            return False
        index = self.skip_newline_index(index + 1)

        while self.token_at(index)[0] == "COMMA":
            index = self.skip_newline_index(index + 1)
            if not self.is_name_token_at(index):
                return False
            index = self.skip_newline_index(index + 1)

        return self.token_at(index)[0] == "SEMICOLON"

    def is_type_only_layout_declaration_start(self, qualifiers, layout):
        if layout is None or not qualifiers:
            return False
        if self.current_token[0] != "ATOMIC_UINT":
            return False
        return self.peek_non_newline()[0] == "SEMICOLON"

    def parse_type_only_layout_declaration(self, qualifiers, layout):
        type_name = self.parse_type()
        self.skip_newlines()
        self.eat("SEMICOLON")
        return {"layout": layout, "qualifiers": qualifiers, "type": type_name}

    def parse_qualifier_only_declarations(self, qualifiers, layout):
        variables = []
        lowered = {q.lower() for q in qualifiers or []}

        while True:
            self.skip_newlines()
            name = self.parse_identifier_name("qualifier-only declaration name")
            var = VariableNode(
                "", name, qualifiers=list(qualifiers or []), layout=layout
            )
            self.apply_variable_io_type(var, lowered)
            variables.append(var)

            self.skip_newlines()
            if self.current_token[0] != "COMMA":
                break
            self.eat("COMMA")

        self.eat("SEMICOLON")
        return variables

    def skip_local_function_prototype(self):
        self.parse_qualifiers()
        self.parse_type()
        self.skip_newlines()
        if self.current_token[0] == "LBRACKET":
            self.parse_array_suffixes()
            self.skip_newlines()
        self.parse_identifier_name("function prototype name")
        self.skip_newlines()
        self.skip_balanced_parentheses()
        self.skip_newlines()
        self.eat("SEMICOLON")

    def is_statement_attribute_list_start(self):
        if self.current_token[0] != "LBRACKET":
            return False
        return self.peek_non_newline()[0] == "LBRACKET"

    def is_hlsl_attribute_list_start(self):
        return self.current_token[0] == "LBRACKET" and not (
            self.is_statement_attribute_list_start() or self.is_bracketed_stage_marker()
        )

    def skip_statement_attribute_list(self):
        self.eat("LBRACKET")
        self.skip_newlines()
        self.eat("LBRACKET")

        while True:
            if self.current_token[0] == "EOF":
                raise OpenGLSyntaxError("Unterminated GLSL statement attribute list")
            if self.current_token[0] == "RBRACKET":
                self.eat("RBRACKET")
                self.skip_newlines()
                self.eat("RBRACKET")
                break
            self.advance()

    def skip_statement_attributes(self):
        while self.skip_attribute_list_if_present():
            self.skip_newlines()

    def skip_attribute_list_if_present(self):
        if self.is_statement_attribute_list_start():
            self.skip_statement_attribute_list()
            return True
        if self.is_hlsl_attribute_list_start():
            self.skip_hlsl_attribute_list()
            return True
        return False

    def skip_hlsl_attribute_list(self):
        self.eat("LBRACKET")
        depth = 1
        while depth:
            if self.current_token[0] == "EOF":
                raise OpenGLSyntaxError("Unterminated HLSL attribute list")
            if self.current_token[0] == "LBRACKET":
                depth += 1
            elif self.current_token[0] == "RBRACKET":
                depth -= 1
            self.advance()

    def parse_condition(self):
        self.skip_newlines()
        if self.is_condition_declaration_start():
            qualifiers = self.parse_qualifiers()
            type_name = self.parse_type()
            self.skip_newlines()
            type_array_sizes = []
            if self.current_token[0] == "LBRACKET":
                type_array_sizes = self.parse_array_suffixes()
                self.skip_newlines()
            declarations = self.parse_variable_declarations(
                type_name,
                qualifiers=qualifiers,
                consume_semicolon=False,
                type_array_sizes=type_array_sizes,
            )
            if len(declarations) != 1:
                raise OpenGLSyntaxError(
                    "GLSL condition declarations must declare one name"
                )
            return declarations[0]
        return self.parse_expression()

    def parse_statement(self):
        self.skip_newlines()
        start = self.index
        self.skip_statement_attributes()
        hint = words_loop_attribute(
            [text for _, text in self.tokens[start : self.index]]
        )
        statement = self.parse_statement_after_attributes()
        return hinted_loop(hint, statement) if hint else statement

    def parse_statement_after_attributes(self):
        if self.current_token[0] in ("RBRACE", "EOF"):
            return None
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            return None
        if self.current_token[0] == "HASH":
            self.parse_preprocessor()
            return None
        if self.current_token[0] == "PRECISION":
            self.parse_precision_statement()
            return None
        if self.current_token[0] == "LBRACE":
            self.eat("LBRACE")
            block = self.parse_block()
            self.eat("RBRACE")
            return BlockNode(block)
        if self.current_token[0] == "IF":
            return self.parse_if_statement()
        if self.current_token[0] == "FOR":
            return self.parse_for_loop()
        if self.current_token[0] == "WHILE":
            return self.parse_while_loop()
        if self.current_token[0] == "DO":
            return self.parse_do_while_loop()
        if self.current_token[0] == "SWITCH":
            return self.parse_switch_statement()
        if self.current_token[0] == "RETURN":
            return self.parse_return_statement()
        if self.current_token[0] == "BREAK":
            self.eat("BREAK")
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
            return BreakNode()
        if self.current_token[0] == "CONTINUE":
            self.eat("CONTINUE")
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
            return ContinueNode()
        if self.current_token[0] == "DISCARD" or self.is_invocation_end_statement():
            # CrossGL's discard stands for both ways to drop a fragment, as HLSL's does.
            self.eat(self.current_token[0])
            if self.current_token[0] == "SEMICOLON":
                self.eat("SEMICOLON")
            return DiscardNode()
        if self.current_token[0] == "STRUCT":
            struct_node, extra_vars = self.parse_struct()
            return [*self.struct_nodes_with_nested(struct_node), *extra_vars]

        if self.is_local_function_prototype_start():
            self.skip_local_function_prototype()
            return None

        if self.is_declaration_start() and not self.is_constructor_expression_start():
            qualifiers = self.parse_qualifiers()
            if self.current_token[0] == "STRUCT":
                struct_node, extra_vars = self.parse_struct(qualifiers=qualifiers)
                return [*self.struct_nodes_with_nested(struct_node), *extra_vars]
            type_name = self.parse_type()
            self.skip_newlines()
            return self.parse_variable_declarations(type_name, qualifiers=qualifiers)
        if self.is_custom_type_declaration_start():
            type_name = self.parse_type()
            self.skip_newlines()
            return self.parse_variable_declarations(type_name, qualifiers=[])

        expr = self.parse_expression()
        self.skip_newlines()
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            return expr
        raise OpenGLSyntaxError(
            f"Expected ';' after expression, got {self.current_token}"
        )

    def is_invocation_end_statement(self):
        """Whether ``demote;`` (GL_EXT_demote_to_helper_invocation) or ``terminateInvocation;`` starts here."""
        return (
            self.current_token[0] == "IDENTIFIER"
            and self.current_token[1] in {"demote", "terminateInvocation"}
            and self.peek_non_newline()[0] == "SEMICOLON"
        )

    def parse_if_statement(self):
        self.eat("IF")
        self.eat("LPAREN")
        condition = self.parse_condition()
        self.eat("RPAREN")
        if_body = self.parse_statement_or_block()
        self.skip_newlines()

        else_body = None
        else_if_chain = []
        while self.current_token[0] == "ELSE" and self.peek_non_newline()[0] == "IF":
            self.eat("ELSE")
            self.skip_newlines()
            self.eat("IF")
            self.eat("LPAREN")
            else_if_condition = self.parse_condition()
            self.eat("RPAREN")
            else_if_body = self.parse_statement_or_block()
            else_if_chain.append((else_if_condition, else_if_body))
            self.skip_newlines()

        if self.current_token[0] == "ELSE":
            self.eat("ELSE")
            else_body = self.parse_statement_or_block()

        node = IfNode(condition, if_body, else_body)
        if else_if_chain:
            node.else_if_chain = else_if_chain
        return node

    def parse_for_loop(self):
        self.eat("FOR")
        self.eat("LPAREN")
        self.skip_newlines()

        init = None
        if self.current_token[0] != "SEMICOLON":
            if self.is_for_init_declaration_start():
                qualifiers = self.parse_qualifiers()
                type_name = self.parse_type()
                self.skip_newlines()
                type_array_sizes = []
                if self.current_token[0] == "LBRACKET":
                    type_array_sizes = self.parse_array_suffixes()
                    self.skip_newlines()
                init_decls = self.parse_variable_declarations(
                    type_name,
                    qualifiers=qualifiers,
                    consume_semicolon=False,
                    type_array_sizes=type_array_sizes,
                )
                if len(init_decls) == 1:
                    init = init_decls[0]
                elif init_decls:
                    init = init_decls
            else:
                # ``k = 0, m = 3``: a comma expression, kept as the list of its operands like the update.
                inits = [self.parse_assignment_expression()]
                self.skip_newlines()
                while self.current_token[0] == "COMMA":
                    self.eat("COMMA")
                    self.skip_newlines()
                    inits.append(self.parse_assignment_expression())
                    self.skip_newlines()
                init = inits[0] if len(inits) == 1 else inits

        self.eat("SEMICOLON")
        self.skip_newlines()

        condition = None
        if self.current_token[0] != "SEMICOLON":
            condition = self.parse_condition()
        self.eat("SEMICOLON")
        self.skip_newlines()

        update = None
        if self.current_token[0] != "RPAREN":
            updates = []
            while True:
                updates.append(self.parse_assignment_expression())
                self.skip_newlines()
                if self.current_token[0] != "COMMA":
                    break
                self.eat("COMMA")
                self.skip_newlines()
            update = updates[0] if len(updates) == 1 else updates
        self.eat("RPAREN")

        body = self.parse_statement_or_block()

        return ForNode(init, condition, update, body)

    def parse_while_loop(self):
        self.eat("WHILE")
        self.eat("LPAREN")
        condition = self.parse_condition()
        self.eat("RPAREN")
        body = self.parse_statement_or_block()
        return WhileNode(condition, body)

    def parse_do_while_loop(self):
        self.eat("DO")
        body = self.parse_statement_or_block()
        self.skip_newlines()
        self.eat("WHILE")
        self.eat("LPAREN")
        condition = self.parse_condition()
        self.eat("RPAREN")
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        return DoWhileNode(body, condition)

    def parse_switch_statement(self):
        self.eat("SWITCH")
        self.eat("LPAREN")
        expression = self.parse_expression()
        self.eat("RPAREN")
        self.skip_newlines()
        self.eat("LBRACE")

        cases = []
        default_statements = None
        default_index = None

        while self.current_token[0] not in ("RBRACE", "EOF"):
            self.skip_newlines()
            if self.current_token[0] in ("RBRACE", "EOF"):
                break
            if self.current_token[0] == "CASE":
                cases.append(self.parse_case_statement())
            elif self.current_token[0] == "DEFAULT":
                self.eat("DEFAULT")
                self.eat("COLON")
                default_statements = []
                default_index = len(cases)
                while self.current_token[0] not in (
                    "CASE",
                    "DEFAULT",
                    "RBRACE",
                    "EOF",
                ):
                    self.skip_newlines()
                    if self.current_token[0] in ("CASE", "DEFAULT", "RBRACE", "EOF"):
                        break
                    stmt = self.parse_statement()
                    if isinstance(stmt, list):
                        default_statements.extend(stmt)
                    elif stmt is not None:
                        default_statements.append(stmt)
            else:
                raise OpenGLSyntaxError(
                    f"Unexpected token in switch statement: {self.current_token}"
                )

        self.eat("RBRACE")
        return record_default_position(
            SwitchNode(expression, cases, default_statements), default_index
        )

    def parse_case_statement(self):
        self.eat("CASE")
        value = self.parse_expression()
        self.eat("COLON")

        statements = []
        while self.current_token[0] not in ("CASE", "DEFAULT", "RBRACE", "EOF"):
            self.skip_newlines()
            if self.current_token[0] in ("CASE", "DEFAULT", "RBRACE", "EOF"):
                break
            stmt = self.parse_statement()
            if isinstance(stmt, list):
                statements.extend(stmt)
            elif stmt is not None:
                statements.append(stmt)
        return CaseNode(value, statements)

    def parse_return_statement(self):
        self.eat("RETURN")
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
            return ReturnNode()
        value = self.parse_expression()
        if self.current_token[0] == "SEMICOLON":
            self.eat("SEMICOLON")
        return ReturnNode(value)

    def parse_expression(self):
        self.skip_newlines()
        return self.parse_comma_expression()

    def parse_comma_expression(self):
        expr = self.parse_assignment_expression()
        self.skip_newlines()
        while self.current_token[0] == "COMMA":
            op = self.current_token[1]
            self.eat("COMMA")
            right = self.parse_assignment_expression()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_assignment_expression(self):
        expr = self.parse_ternary()
        self.skip_newlines()
        if self.current_token[0] in ASSIGNMENT_TOKENS:
            op = ASSIGNMENT_TOKENS[self.current_token[0]]
            self.eat(self.current_token[0])
            right = self.parse_assignment_expression()
            return AssignmentNode(expr, right, op)
        return expr

    def parse_ternary(self):
        expr = self.parse_logical_or()
        self.skip_newlines()
        if self.current_token[0] == "QUESTION":
            self.eat("QUESTION")
            true_expr = self.parse_expression()
            self.skip_newlines()
            self.eat("COLON")
            # GLSL 4.60 section 9 (grammar): logical_or_expression QUESTION expression COLON
            # assignment_expression. The false branch stops at a comma, which separates the next argument.
            false_expr = self.parse_assignment_expression()
            return TernaryOpNode(expr, true_expr, false_expr)
        return expr

    def parse_logical_or(self):
        expr = self.parse_logical_xor()
        self.skip_newlines()
        while self.current_token[0] == "LOGICAL_OR":
            op = self.current_token[1]
            self.eat("LOGICAL_OR")
            right = self.parse_logical_xor()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_logical_xor(self):
        expr = self.parse_logical_and()
        self.skip_newlines()
        while self.current_token[0] == "LOGICAL_XOR":
            op = self.current_token[1]
            self.eat("LOGICAL_XOR")
            right = self.parse_logical_and()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_logical_and(self):
        expr = self.parse_bitwise_or()
        self.skip_newlines()
        while self.current_token[0] == "LOGICAL_AND":
            op = self.current_token[1]
            self.eat("LOGICAL_AND")
            right = self.parse_bitwise_or()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_bitwise_or(self):
        expr = self.parse_bitwise_xor()
        self.skip_newlines()
        while self.current_token[0] == "BITWISE_OR":
            op = self.current_token[1]
            self.eat("BITWISE_OR")
            right = self.parse_bitwise_xor()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_bitwise_xor(self):
        expr = self.parse_bitwise_and()
        self.skip_newlines()
        while self.current_token[0] == "BITWISE_XOR":
            op = self.current_token[1]
            self.eat("BITWISE_XOR")
            right = self.parse_bitwise_and()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_bitwise_and(self):
        expr = self.parse_equality()
        self.skip_newlines()
        while self.current_token[0] == "BITWISE_AND":
            op = self.current_token[1]
            self.eat("BITWISE_AND")
            right = self.parse_equality()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_equality(self):
        expr = self.parse_relational()
        self.skip_newlines()
        while self.current_token[0] in ("EQUAL", "NOT_EQUAL"):
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_relational()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_relational(self):
        expr = self.parse_shift()
        self.skip_newlines()
        while self.current_token[0] in (
            "LESS_THAN",
            "LESS_EQUAL",
            "GREATER_THAN",
            "GREATER_EQUAL",
        ):
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_shift()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_shift(self):
        expr = self.parse_additive()
        self.skip_newlines()
        while self.current_token[0] in ("SHIFT_LEFT", "SHIFT_RIGHT"):
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_additive()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_additive(self):
        expr = self.parse_multiplicative()
        self.skip_newlines()
        while self.current_token[0] in ("PLUS", "MINUS"):
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_multiplicative()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_multiplicative(self):
        expr = self.parse_unary()
        self.skip_newlines()
        while self.current_token[0] in ("MULTIPLY", "DIVIDE", "MOD"):
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_unary()
            expr = BinaryOpNode(expr, op, right)
            self.skip_newlines()
        return expr

    def parse_unary(self):
        self.skip_newlines()
        if self.is_c_style_cast_start():
            return self.parse_c_style_cast()
        if self.current_token[0] in ("PLUS", "MINUS", "LOGICAL_NOT", "BITWISE_NOT"):
            op = self.current_token[1]
            self.eat(self.current_token[0])
            operand = self.parse_unary()
            return UnaryOpNode(op, operand)
        if self.current_token[0] in ("INCREMENT", "DECREMENT"):
            op = self.current_token[1]
            self.eat(self.current_token[0])
            operand = self.parse_unary()
            return UnaryOpNode(op, operand)
        return self.parse_postfix()

    def is_c_style_cast_start(self):
        if self.current_token[0] != "LPAREN":
            return False

        index = self.skip_newline_index(self.index + 1)
        if not self.is_cast_type_token_at(index):
            return False

        index = self.skip_cast_type_index(index)
        index = self.skip_array_suffixes_index(index)
        index = self.skip_newline_index(index)
        if self.token_at(index)[0] != "RPAREN":
            return False

        next_index = self.skip_newline_index(index + 1)
        return self.can_start_cast_operand(self.token_at(next_index))

    def is_cast_type_token_at(self, index):
        if self.is_unsigned_int_type_start_at(index):
            return True
        token_type, token_value = self.token_at(index)
        if token_type in TYPE_TOKENS:
            return True
        if token_type != "IDENTIFIER":
            return False
        return (
            token_value in self.known_type_names
            or token_value in TEMPLATE_TYPE_NAMES
            or self.is_explicit_arithmetic_type_name(token_value)
        )

    def is_explicit_arithmetic_type_name(self, value):
        return bool(EXPLICIT_ARITHMETIC_TYPE_RE.match(str(value)))

    def skip_cast_type_index(self, index):
        if self.is_unsigned_int_type_start_at(index):
            return self.skip_unsigned_int_type_index(index)
        index = self.skip_newline_index(index + 1)
        return self.skip_type_template_suffix_index(index)

    def can_start_cast_operand(self, token):
        token_type, token_value = token
        if token_type in (
            "LPAREN",
            "LBRACE",
            "NUMBER",
            "TRUE",
            "FALSE",
            "STRING",
            "CHAR_LITERAL",
            "PLUS",
            "MINUS",
            "LOGICAL_NOT",
            "BITWISE_NOT",
            "INCREMENT",
            "DECREMENT",
        ):
            return True
        if token_type in TYPE_TOKENS or self.is_name_token_at_token(token):
            return True
        return token_type == "IDENTIFIER" and token_value in self.known_type_names

    def is_name_token_at_token(self, token):
        return token[0] in NAME_TOKENS | CONTEXTUAL_NAME_TOKENS

    def parse_c_style_cast(self):
        self.eat("LPAREN")
        type_name = self.parse_type()
        self.skip_newlines()
        if self.current_token[0] == "LBRACKET":
            type_name = self.type_name_with_array_suffixes(
                type_name, self.parse_array_suffixes()
            )
            self.skip_newlines()
        self.eat("RPAREN")
        operand = self.parse_unary()
        return FunctionCallNode(VariableNode("", type_name), [operand])

    def parse_postfix(self):
        expr = self.parse_primary()
        while True:
            self.skip_newlines()
            if self.is_array_constructor_suffix(expr):
                element_type, sizes = expr.name, []
                while self.current_token[0] == "LBRACKET":
                    self.eat("LBRACKET")
                    size = None
                    if self.current_token[0] != "RBRACKET":
                        size = self.parse_expression()
                    sizes.append(size)
                    self.eat("RBRACKET")
                    self.skip_newlines()
                args = self.parse_call_arguments()
                expr = InitializerListNode(args)
                expr.constructed_type = element_type, sizes
                continue
            if self.current_token[0] == "LBRACKET":
                self.eat("LBRACKET")
                index = self.parse_expression()
                self.eat("RBRACKET")
                expr = ArrayAccessNode(expr, index)
                continue
            if self.current_token[0] == "DOT":
                self.eat("DOT")
                member = self.parse_identifier_name("member name")
                expr = MemberAccessNode(expr, member)
                continue
            if self.current_token[0] == "LPAREN":
                args = self.parse_call_arguments()
                expr = FunctionCallNode(expr, args)
                continue
            if self.current_token[0] in ("INCREMENT", "DECREMENT"):
                op = self.current_token[1]
                self.eat(self.current_token[0])
                expr = PostfixOpNode(expr, op)
                continue
            break
        return expr

    @staticmethod
    def declared_subroutine_uniforms(tokens):
        """The names that the ``subroutine uniform`` declarations among ``tokens`` declare."""
        tokens = [token for token in tokens if token[0] != "NEWLINE"]
        names = set()
        for index, token in enumerate(tokens[:-1]):
            if token[0] != "SUBROUTINE" or tokens[index + 1][0] != "UNIFORM":
                continue
            for previous, declared in zip(tokens[index + 2 :], tokens[index + 3 :]):
                if declared[0] == "SEMICOLON":
                    break
                if declared[0] == "IDENTIFIER" and previous[0] in {
                    "IDENTIFIER",
                    "COMMA",
                }:
                    names.add(declared[1])
        return names

    def is_array_constructor_suffix(self, expr):
        if not isinstance(expr, VariableNode) or self.current_token[0] != "LBRACKET":
            return False
        if expr.name in self.subroutine_uniform_names:
            return False  # ``shade[1](n)`` calls an element.

        idx = self.index
        saw_suffix = False
        while idx < len(self.tokens):
            while idx < len(self.tokens) and self.tokens[idx][0] == "NEWLINE":
                idx += 1
            if idx >= len(self.tokens) or self.tokens[idx][0] != "LBRACKET":
                break

            saw_suffix = True
            depth = 0
            while idx < len(self.tokens):
                token_type = self.tokens[idx][0]
                if token_type == "LBRACKET":
                    depth += 1
                elif token_type == "RBRACKET":
                    depth -= 1
                    if depth == 0:
                        idx += 1
                        break
                idx += 1
            else:
                return False

        while idx < len(self.tokens) and self.tokens[idx][0] == "NEWLINE":
            idx += 1
        return saw_suffix and idx < len(self.tokens) and self.tokens[idx][0] == "LPAREN"

    def parse_call_arguments(self):
        self.eat("LPAREN")
        args = []
        self.skip_newlines()
        if self.current_token[0] != "RPAREN":
            while True:
                args.append(self.parse_assignment_expression())
                self.skip_newlines()
                if self.current_token[0] != "COMMA":
                    break
                self.eat("COMMA")
                self.skip_newlines()
        self.eat("RPAREN")
        return args

    def parse_primary(self):
        self.skip_newlines()
        if self.current_token[0] == "LPAREN":
            self.eat("LPAREN")
            expr = self.parse_expression()
            self.eat("RPAREN")
            return expr
        if self.current_token[0] == "LBRACE":
            return self.parse_initializer_list()
        if self.current_token[0] == "NUMBER":
            value = self.current_token[1]
            self.eat("NUMBER")
            return NumberNode(value)
        if self.current_token[0] in ("TRUE", "FALSE"):
            value = self.current_token[1]
            self.advance()
            return value
        if self.current_token[0] in TYPE_TOKENS or self.is_name_token():
            name = self.current_token[1]
            self.advance()
            if name in TEMPLATE_TYPE_NAMES or (
                # Only the constructor of a built-in type: ``a < b && c > (d)`` is a comparison.
                name in TEMPLATE_DECLARATION_TYPE_NAMES
                and self.is_template_call_suffix_start()
            ):
                name += self.parse_type_template_suffix()
            return VariableNode("", name)
        if self.current_token[0] in ("STRING", "CHAR_LITERAL"):
            value = self.current_token[1]
            self.advance()
            return value
        raise OpenGLSyntaxError(f"Unexpected token in expression: {self.current_token}")

    def is_template_call_suffix_start(self):
        if self.current_token[0] != "LESS_THAN":
            return False
        index = self.skip_type_template_suffix_index(self.index)
        index = self.skip_newline_index(index)
        return self.token_at(index)[0] == "LPAREN"

    def parse_initializer_list(self):
        self.eat("LBRACE")
        elements = []
        self.skip_newlines()
        while self.current_token[0] != "RBRACE":
            elements.append(self.parse_assignment_expression())
            self.skip_newlines()
            if self.current_token[0] == "COMMA":
                self.eat("COMMA")
                self.skip_newlines()
                if self.current_token[0] == "RBRACE":
                    break
                continue
            break
        self.eat("RBRACE")
        return InitializerListNode(elements)
