"""CrossGL-to-WebGL GLSL ES code generator."""

from copy import copy

from ..ast import (
    BinaryOpNode,
    FunctionCallNode,
    PreprocessorNode,
    StageMap,
    TernaryOpNode,
)
from ..semantics.glsl_es_level_clamps import lower_es_level_clamps
from ..semantics.glsl_es_level_queries import lower_es_level_queries
from ..semantics.glsl_es_shadow_offsets import lower_es_shadow_offsets
from ..semantics.one_dimensional_textures import widen_one_dimensional_textures
from ..semantics.webgl_buffer_textures import (
    buffer_texture_records,
    with_buffer_texture_header,
)
from ..semantics.webgl_early_tests import drop_early_tests
from .array_utils import format_c_style_array_declaration
from .GLSL_codegen import (
    GLSLCodeGen,
    OpenGLArithmeticConversionError,
    OpenGLBooleanCompoundAssignmentError,
    OpenGLBooleanOrderedIntrinsicError,
    OpenGLIndexTypeError,
    OpenGLPreciseQualifierError,
    OpenGLStructConstructionError,
)
from .glsl_es_expression_forms import GLSLESExpressionFormsMixin
from .glsl_es_varying_links import es300_linked_varying_name, program_identifier_names
from .glsl_refusals import WebGLLoweringRefused
from .glsl_target_builtins import (
    WEBGL_UNAVAILABLE_BUILTINS,
    WEBGL_UNAVAILABLE_FUNCTION_PATTERNS,
)
from .glsl_unused_resources import without_unused_resources
from .index_range_contracts import WEBGL_INDEX_PROFILE, check_index_ranges
from .sampler_pairs import combined_texture_type
from .stage_refusals import StageUnsupportedError
from .stage_utils import (
    STAGE_QUALIFIER_NAMES,
    normalize_stage_name,
    requested_stage_name,
)


def webgl_refusal(reason):
    """Return the typed refusal for a construct WebGL 2 (GLSL ES 3.00) cannot express.

    GLSL ES 3.00 lacks storage buffers, storage images, atomics and texture gathers (added in GLSL ES 3.10),
    multisampled and cube-array samplers (3.10 and 3.20), 1D, rectangle and buffer samplers, and 64-bit
    floating point. A program that uses one is refused rather than emitted without it.
    """
    return WebGLLoweringRefused((reason,))


class WebGLArithmeticConversionError(OpenGLArithmeticConversionError):
    """Raised when source arithmetic has no faithful GLSL ES conversion plan."""

    project_diagnostic_code = "project.translate.webgl-arithmetic-conversion-invalid"
    missing_capabilities = ("webgl.arithmetic-conversion-lowering",)


class WebGLBooleanCompoundAssignmentError(OpenGLBooleanCompoundAssignmentError):
    """Raised when a boolean compound assignment cannot be lowered safely."""

    project_diagnostic_code = (
        "project.translate.webgl-boolean-compound-assignment-invalid"
    )
    missing_capabilities = ("webgl.boolean-compound-assignment-lowering",)


class WebGLBooleanOrderedIntrinsicError(OpenGLBooleanOrderedIntrinsicError):
    """Raised when boolean min/max operands have no faithful GLSL ES lowering."""

    project_diagnostic_code = (
        "project.translate.webgl-boolean-ordered-intrinsic-unrepresentable"
    )
    missing_capabilities = ("webgl.boolean-ordered-intrinsic-lowering",)


class WebGLStructConstructionError(OpenGLStructConstructionError):
    """Raised when a source structure conversion has no faithful GLSL ES form."""

    project_diagnostic_code = "project.translate.webgl-struct-construction-unsupported"
    missing_capabilities = ("webgl.struct-conversion-construction",)


class WebGLIndexTypeError(OpenGLIndexTypeError):
    """Raised when a source subscript has no legal GLSL ES index contract."""

    project_diagnostic_code = "project.translate.webgl-index-type-unsupported"
    missing_capabilities = ("webgl.index-width-normalization",)


class WebGLPreciseQualifierError(OpenGLPreciseQualifierError):
    """Raised when source arithmetic must be evaluated as written in GLSL ES 3.00."""

    project_diagnostic_code = "project.translate.webgl-precise-unsupported"
    missing_capabilities = ("webgl.precise-qualifier",)


class WebGLCodeGen(GLSLESExpressionFormsMixin, GLSLCodeGen):
    """Generate WebGL 2.0 compatible GLSL ES output from CrossGL ASTs."""

    GLSL_TARGET_DISPLAY_NAME = "WebGL"
    GLSL_IMPLICIT_LITERAL_CONVERSIONS = False
    GLSL_UNAVAILABLE_BUILTINS = WEBGL_UNAVAILABLE_BUILTINS
    GLSL_UNAVAILABLE_FUNCTION_PATTERNS = WEBGL_UNAVAILABLE_FUNCTION_PATTERNS
    webgl_program_identifier_names = frozenset()
    webgl_subgroup_barrier_helpers = {}
    # WebGL 2 exposes no GL_EXT_texture_shadow_lod.
    GLSL_SHADOW_LOD_EXTENSION_SUPPORTED = False
    # WebGL has no Vulkan compilation.
    GLSL_VULKAN_RESOURCE_FORMS = False
    LOWERING_REFUSAL_TYPE = WebGLLoweringRefused
    GLSL_ARITHMETIC_CONVERSION_ERROR = WebGLArithmeticConversionError
    GLSL_ES_OUTPUT = True
    GLSL_BOOLEAN_COMPOUND_ASSIGNMENT_ERROR = WebGLBooleanCompoundAssignmentError
    GLSL_BOOLEAN_ORDERED_INTRINSIC_ERROR = WebGLBooleanOrderedIntrinsicError
    GLSL_STRUCT_CONSTRUCTION_ERROR = WebGLStructConstructionError
    GLSL_INDEX_RANGE_ERROR = WebGLIndexTypeError
    GLSL_PRECISE_QUALIFIER_ERROR = WebGLPreciseQualifierError
    GLSL_PRECISE_QUALIFIER_REMEDY = (
        "WebGL 2 shaders are GLSL ES 3.00, so translate the shader for a "
        "desktop OpenGL or GLSL ES 3.20 target instead"
    )
    GLSL_INDEX_TARGET_PROFILE = WEBGL_INDEX_PROFILE
    GLSL_SUPPORTED_ARITHMETIC_INTEGER_WIDTHS = frozenset({32})
    GLSL_SUPPORTED_ARITHMETIC_FLOATING_WIDTHS = frozenset({32})
    BUILTIN_INTERFACE_BLOCK_NAMES = {"gl_PerVertex"}
    GLSL_RESERVED_IDENTIFIER_PREFIXES = ("gl_", "webgl_", "_webgl_")
    GLSL_RESERVES_BUILTIN_FUNCTION_NAMES = True
    UNSUPPORTED_STAGE_NAMES = (
        {
            "compute",
            "geometry",
            "tessellation_control",
            "tessellation_evaluation",
        }
        | GLSLCodeGen.MESH_STAGE_NAMES
        | GLSLCodeGen.RAY_STAGE_NAMES
    )
    DEFAULT_PRECISION_LINES = (
        ("float", "precision highp float;"),
        ("int", "precision highp int;"),
    )
    SUPPORTED_STAGE_NAMES = {"fragment", "vertex"}
    STORAGE_IMAGE_INTRINSIC_NAMES = {
        "imageLoad",
        "imageStore",
        "imageSize",
        "imageSamples",
        "imageAtomicAdd",
        "imageAtomicMin",
        "imageAtomicMax",
        "imageAtomicAnd",
        "imageAtomicOr",
        "imageAtomicXor",
        "imageAtomicExchange",
        "imageAtomicCompSwap",
    }
    ATOMIC_INTRINSIC_NAMES = GLSLCodeGen.GLSL_MEMORY_ATOMIC_FUNCTIONS | {
        "atomicCounterIncrement",
        "atomicCounterDecrement",
        "atomicCounter",
        "atomicCounterAdd",
    }
    GLSL_ES_310_TEXTURE_INTRINSIC_NAMES = {
        "textureGather",
        "textureGatherOffset",
        "textureGatherOffsets",
        "textureGatherCompare",
        "textureGatherCompareOffset",
        "textureGatherCompareOffsets",
    }
    UNSUPPORTED_SAMPLED_RESOURCE_TYPES = {
        "sampler1D",
        "sampler1DArray",
        "sampler2DMS",
        "sampler2DMSArray",
        "sampler2DRect",
        "samplerBuffer",
        "samplerCubeArray",
        "samplerCubeArrayShadow",
        "isampler1D",
        "isampler1DArray",
        "isampler2DMS",
        "isampler2DMSArray",
        "isampler2DRect",
        "isamplerBuffer",
        "isamplerCubeArray",
        "usampler1D",
        "usampler1DArray",
        "usampler2DMS",
        "usampler2DMSArray",
        "usampler2DRect",
        "usamplerBuffer",
        "usamplerCubeArray",
    }
    UNSUPPORTED_FLOAT64_TYPES = {
        "double",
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
    }

    def set_index_ranges(self, policy):
        """WebGL 2 has no 64-bit integers to compute an index in, so each one needs a proved range."""
        check_index_ranges(policy)

    def default_glsl_version_line(self, ast, target_stage=None):
        return "#version 300 es"

    def glsl_wave_operations(self, ast, target_stage=None):
        # Reuse the GLSL prepass once function declarations are known, so a
        # user function can still shadow a plain Metal SIMD alias.
        operations = super().glsl_wave_operations(ast, target_stage)
        unsupported = operations & self.GLSL_WAVE_INTRINSIC_ARITIES.keys()
        if unsupported:
            raise webgl_refusal(
                "WebGL 2 (GLSL ES 3.00) does not support "
                f"subgroup intrinsic '{min(unsupported)}'"
            )
        return operations

    def synchronization_function_call(self, func_name, args, *, source_location=None):
        if func_name in self.GLSL_SUBGROUP_BARRIER_FUNCTIONS:
            stage = self.current_stage_entry_type
            helpers = self.webgl_subgroup_barrier_helpers
            if func_name not in helpers.get(None, ()) and func_name not in helpers.get(
                stage, ()
            ):
                raise webgl_refusal(
                    "WebGL 2 (GLSL ES 3.00) does not support "
                    f"subgroup barrier '{func_name}'"
                )
        return super().synchronization_function_call(
            func_name, args, source_location=source_location
        )

    def map_type(self, vtype):
        mapped_type = super().map_type(vtype)
        base_type = mapped_type.split("[", 1)[0].rstrip("*&")
        if base_type in self.UNSUPPORTED_FLOAT64_TYPES:
            raise webgl_refusal(
                "WebGL target does not support 64-bit floating-point type "
                f"'{base_type}'"
            )
        return mapped_type

    def glsl_apply_narrow_integer_contract(self, generated, value_type):
        contract = self.glsl_narrow_integer_contract(value_type)
        if contract is None:
            return generated
        bits = int(contract["bits"])
        if contract["signed"]:
            shift = 32 - bits
            return f"(({generated} << {shift}) >> {shift})"

        mask = f"{(1 << bits) - 1}u"
        if contract["width"] > 1:
            mask = f"{contract['mapped']}({mask})"
        return f"({generated} & {mask})"

    def map_image_base_type_with_format(self, vtype, node=None):
        if self.is_storage_image_type(vtype):
            raise webgl_refusal(
                "WebGL target does not support storage image resource "
                f"'{self.resource_node_name(node, '<unnamed>')}' "
                f"({self.type_name_string(self.resource_base_type(vtype))})"
            )
        mapped_type = super().map_image_base_type_with_format(vtype, node)
        return self.sampled_image_type(mapped_type)

    def glsl_resource_binding_layouts_supported(self, version_line):
        return False

    def glsl_version_line_is_fixed(self):
        # WebGL 2 compiles GLSL ES 3.00 only.
        return True

    def should_emit_glsl_preprocessor_directive(self, directive):
        # A source ``#version`` names the source's language; WebGL 2 output is always GLSL ES 3.00.
        if isinstance(directive, PreprocessorNode):
            if str(directive.directive).lstrip("#").strip() == "version":
                return False
        elif str(directive).strip().startswith("#version"):
            return False
        return super().should_emit_glsl_preprocessor_directive(directive)

    def generate_expression(self, expr, is_main=False):
        replacement = getattr(self, "_webgl_expression_replacements", {}).get(id(expr))
        if replacement is not None:
            return replacement
        if isinstance(expr, FunctionCallNode):
            self.validate_webgl_function_call_support(self.function_call_name(expr))
        es_form = self.glsl_es_expression_form(expr)
        if es_form is not None:
            return es_form
        return super().generate_expression(expr, is_main=is_main)

    _webgl_selection_slots = None

    def generate_statement(self, stmt, indent=0):
        # A nested expression (including a for-loop header) cannot declare a
        # temporary. Declare it ahead of the enclosing statement, leaving the
        # actual selection at its original evaluation point.
        if self._webgl_selection_slots is not None:
            return super().generate_statement(stmt, indent)
        slots = self._webgl_selection_slots = []
        try:
            rendered = super().generate_statement(stmt, indent)
        finally:
            self._webgl_selection_slots = None
        if not slots:
            return rendered
        prefix = "    " * indent
        return "".join(f"{prefix}{kind} {name};\n" for kind, name in slots) + rendered

    def generate_glsl_ternary_expression(self, expr):
        # WebGL 2 forbids a conditional with structure operands, even in ESSL 3.00.
        kind = self.glsl_source_expression_type(expr.true_expr)
        if (
            not isinstance(kind, str)
            or kind not in self.structs_by_name
            or kind != self.glsl_source_expression_type(expr.false_expr)
        ):
            return super().generate_glsl_ternary_expression(expr)
        condition = self.generate_glsl_boolean_context(expr.condition)
        yes = self.glsl_structure_arm(expr.true_expr, kind)
        no = self.glsl_structure_arm(expr.false_expr, kind)
        if condition in ("true", "false"):
            return yes if condition == "true" else no
        mapped = self.map_type(kind)
        if self.glsl_es_constant_expression(expr):
            # Both constructor arguments are constant expressions. Indexing
            # a constant array also keeps an enclosing const initializer legal.
            return f"({mapped}[2]({no}, {yes})[int({condition})])"
        if self._webgl_selection_slots is None:
            raise webgl_refusal(
                "WebGL cannot select a run-time structure in a global initializer"
            )
        # Do not hide a user function or uniform referenced by either arm.
        used = (
            self.current_glsl_synthetic_local_names
            | self.webgl_program_identifier_names
        )
        name = self.glsl_synthetic_local_identifier("crossgl_selected", used)
        self.current_glsl_synthetic_local_names.add(name)
        self._webgl_selection_slots.append((mapped, name))
        # The conditional itself has Boolean operands. Only the chosen arm
        # executes its assignment, and the final comma reads the saved value.
        return (
            f"(({condition} ? (({name} = {yes}), true) : "
            f"(({name} = {no}), false)), {name})"
        )

    def local_variable_qualifier(self, node):
        qualifier = super().local_variable_qualifier(node)
        name = getattr(node, "name", None)
        if qualifier.startswith("const ") and self.glsl_es_local_const_allowed(node):
            return qualifier
        self.glsl_es_constant_locals.discard(name)
        return (
            qualifier[len("const ") :] if qualifier.startswith("const ") else qualifier
        )

    def validate_webgl_function_call_support(self, func_name):
        if func_name in self.STORAGE_IMAGE_INTRINSIC_NAMES:
            raise webgl_refusal(
                "WebGL target does not support storage image intrinsic "
                f"'{func_name}'"
            )
        if func_name in self.GLSL_ES_310_TEXTURE_INTRINSIC_NAMES:
            raise webgl_refusal(
                "WebGL target requires GLSL ES 3.00 and does not support "
                f"texture gather intrinsic '{func_name}'"
            )
        if func_name in self.ATOMIC_INTRINSIC_NAMES:
            raise webgl_refusal(
                f"WebGL target does not support atomic operation '{func_name}'"
            )

    def generate_glsl_interface_block_declaration(self, node):
        if self.is_webgl_builtin_interface_block(node):
            return ""
        return super().generate_glsl_interface_block_declaration(node)

    def is_webgl_builtin_interface_block(self, node):
        if not self.is_glsl_interface_block_struct(node):
            return False
        return (
            self.glsl_interface_block_name(node) in self.BUILTIN_INTERFACE_BLOCK_NAMES
        )

    def glsl_dynamic_resource_call_dispatch_info(self, expr):
        dispatch = super().glsl_dynamic_resource_call_dispatch_info(expr)
        if dispatch is not None:
            return dispatch
        if not isinstance(expr, FunctionCallNode):
            return None

        func_name = self.function_call_name(expr)
        if not func_name:
            return None
        args = list(getattr(expr, "arguments", getattr(expr, "args", [])) or [])
        dynamic_info = self.webgl_dynamic_sampler_call_info(func_name, args)
        if dynamic_info is None:
            return None

        cases = []
        for index in range(dynamic_info["array_size"]):
            static_args = list(args)
            static_args[dynamic_info["arg_index"]] = (
                self.glsl_static_array_access_argument(dynamic_info, index)
            )
            # Rendered as the call itself, so that texture built-ins drop explicit samplers and take their
            # GLSL ES spelling as they would with a constant index.
            static_call = copy(expr)
            static_call.arguments = static_call.args = static_args
            cases.append((index, self.generate_expression(static_call)))

        return {
            "index_expr": dynamic_info["index_expr"],
            "cases": cases,
            "return_type": self.expression_result_type(expr),
        }

    def webgl_dynamic_sampler_call_info(self, func_name, args):
        direct_info = self.webgl_direct_dynamic_sampler_array_call_info(func_name, args)
        if direct_info is not None:
            return direct_info
        return self.webgl_dynamic_sampler_array_call_info(func_name, args)

    def webgl_direct_dynamic_sampler_array_call_info(self, func_name, args):
        if (
            not args
            or func_name in self.STORAGE_IMAGE_INTRINSIC_NAMES
            or func_name not in self.texture_resource_operation_names()
        ):
            return None

        dynamic_info = self.glsl_dynamic_resource_array_access_info(
            args[0],
            self.current_resource_aliases,
        )
        if dynamic_info is None:
            return None

        texture_type = self.texture_declared_resource_type(dynamic_info["array_expr"])
        if texture_type is None:
            texture_type = self.expression_result_type(args[0])
        if not self.is_sampled_texture_type(texture_type):
            return None

        return {
            "arg_index": 0,
            **dynamic_info,
        }

    def webgl_dynamic_sampler_array_call_info(self, func_name, args):
        callee = self.function_definitions.get(func_name)
        if callee is None:
            return None

        params = list(getattr(callee, "parameters", getattr(callee, "params", [])))
        dynamic_arg = None
        for index, (param, arg) in enumerate(zip(params, args or [])):
            param_type = self.type_name_string(
                getattr(param, "param_type", getattr(param, "vtype", None))
            )
            if not self.is_sampled_texture_type(param_type):
                continue
            dynamic_info = self.glsl_dynamic_resource_array_access_info(
                arg,
                self.current_resource_aliases,
            )
            if dynamic_info is None:
                continue
            if dynamic_arg is not None:
                return None
            dynamic_arg = {
                "arg_index": index,
                **dynamic_info,
            }

        return dynamic_arg

    def webgl_nested_dynamic_sampler_expression_info(self, expr):
        if not self.webgl_dynamic_sampler_expression_can_be_lifted(expr):
            return None
        matches = []
        for node in self.walk_ast(expr):
            if node is expr or not isinstance(node, FunctionCallNode):
                continue
            func_name = self.function_call_name(node)
            if not func_name:
                continue
            args = list(getattr(node, "arguments", getattr(node, "args", [])) or [])
            dynamic_info = self.webgl_dynamic_sampler_call_info(func_name, args)
            if dynamic_info is None:
                continue
            dispatch = self.glsl_dynamic_resource_call_dispatch_info(node)
            if dispatch is None:
                continue
            matches.append(
                {
                    "call": node,
                    "dispatch": dispatch,
                    "return_type": (
                        dispatch.get("return_type")
                        or self.expression_result_type(node)
                        or "float"
                    ),
                }
            )
        if len(matches) != 1:
            return None
        return matches[0]

    def webgl_dynamic_sampler_expression_can_be_lifted(self, expr):
        for node in self.walk_ast(expr):
            if isinstance(node, TernaryOpNode):
                return False
            if isinstance(node, BinaryOpNode):
                op = self.map_operator(getattr(node, "op", None))
                if op in {"&&", "||"}:
                    return False
        return True

    def webgl_unique_dynamic_sampler_temp_name(self):
        return self.glsl_synthetic_local_identifier("crossgl_dynamic_sampler_value")

    def webgl_render_expression_with_replacement(
        self,
        expr,
        call,
        replacement,
        expected_type,
    ):
        previous_replacements = getattr(self, "_webgl_expression_replacements", {})
        self._webgl_expression_replacements = {
            **previous_replacements,
            id(call): replacement,
        }
        try:
            return self.generate_expression_with_expected(expr, expected_type)
        finally:
            self._webgl_expression_replacements = previous_replacements

    def webgl_generate_nested_dynamic_sampler_prefix(self, nested_info, indent):
        temp_name = self.webgl_unique_dynamic_sampler_temp_name()
        temp_type = nested_info["return_type"]
        self.local_variable_types[temp_name] = temp_type
        indent_str = "    " * indent
        declaration = format_c_style_array_declaration(
            self.map_type(temp_type),
            temp_name,
        )
        code = f"{indent_str}{declaration};\n"
        code += self.generate_glsl_dynamic_resource_switch_statement(
            nested_info["dispatch"],
            indent,
            lambda call: f"{temp_name} = {call};",
            f"{temp_name} = {self.zero_value_expression(temp_type)};",
        )
        return temp_name, code

    def generate_glsl_dynamic_resource_call_assignment_statement(
        self,
        expr,
        target,
        target_type,
        indent,
    ):
        direct_statement = (
            super().generate_glsl_dynamic_resource_call_assignment_statement(
                expr,
                target,
                target_type,
                indent,
            )
        )
        if direct_statement is not None:
            return direct_statement

        nested_info = self.webgl_nested_dynamic_sampler_expression_info(expr)
        if nested_info is None:
            return None

        temp_name, code = self.webgl_generate_nested_dynamic_sampler_prefix(
            nested_info,
            indent,
        )
        rendered_expr = self.webgl_render_expression_with_replacement(
            expr,
            nested_info["call"],
            temp_name,
            target_type,
        )
        indent_str = "    " * indent
        code += f"{indent_str}{target} = {rendered_expr};\n"
        return code

    def generate_glsl_dynamic_resource_assignment_node(self, stmt, indent):
        direct_statement = super().generate_glsl_dynamic_resource_assignment_node(
            stmt,
            indent,
        )
        if direct_statement is not None:
            return direct_statement

        left_node = getattr(stmt, "target", getattr(stmt, "left", None))
        right_node = getattr(stmt, "value", getattr(stmt, "right", None))
        op = self.map_operator(getattr(stmt, "operator", getattr(stmt, "op", "=")))
        if op != "=":
            return None
        nested_info = self.webgl_nested_dynamic_sampler_expression_info(right_node)
        if nested_info is None:
            return None
        self.validate_glsl_buffer_block_assignment_target(left_node, op)
        expected_type = self.glsl_tessellation_factor_assignment_expected_type(
            left_node
        )
        if expected_type is not None:
            self.validate_glsl_tessellation_factor_assignment_value(
                left_node,
                right_node,
            )
        else:
            expected_type = self.expression_result_type(left_node)
        left = self.generate_glsl_buffer_block_mutation_target(left_node)
        return self.generate_glsl_dynamic_resource_call_assignment_statement(
            right_node,
            left,
            expected_type,
            indent,
        )

    def generate_glsl_dynamic_resource_call_expression_statement(self, expr, indent):
        direct_statement = (
            super().generate_glsl_dynamic_resource_call_expression_statement(
                expr,
                indent,
            )
        )
        if direct_statement is not None:
            return direct_statement

        nested_info = self.webgl_nested_dynamic_sampler_expression_info(expr)
        if nested_info is None:
            return None

        temp_name, code = self.webgl_generate_nested_dynamic_sampler_prefix(
            nested_info,
            indent,
        )
        rendered_expr = self.webgl_render_expression_with_replacement(
            expr,
            nested_info["call"],
            temp_name,
            None,
        )
        indent_str = "    " * indent
        code += f"{indent_str}{rendered_expr};\n"
        return code

    def generate_glsl_dynamic_resource_call_return_statement(self, expr, indent):
        if self.current_stage_output is not None:
            direct_dispatch = self.glsl_dynamic_resource_call_dispatch_info(expr)
            if direct_dispatch is not None:
                indent_str = "    " * indent
                return_type = (
                    direct_dispatch.get("return_type")
                    or self.expression_result_type(expr)
                    or self.current_function_return_type
                )
                return (
                    self.generate_glsl_dynamic_resource_switch_statement(
                        direct_dispatch,
                        indent,
                        lambda call: f"{self.current_stage_output['name']} = {call};",
                        (
                            f"{self.current_stage_output['name']} = "
                            f"{self.zero_value_expression(return_type)};"
                        ),
                    )
                    + f"{indent_str}return;\n"
                )

            nested_info = self.webgl_nested_dynamic_sampler_expression_info(expr)
            if nested_info is not None:
                temp_name, code = self.webgl_generate_nested_dynamic_sampler_prefix(
                    nested_info,
                    indent,
                )
                rendered_expr = self.webgl_render_expression_with_replacement(
                    expr,
                    nested_info["call"],
                    temp_name,
                    self.current_function_return_type,
                )
                indent_str = "    " * indent
                code += f"{indent_str}{self.current_stage_output['name']} = {rendered_expr};\n"
                code += f"{indent_str}return;\n"
                return code

        direct_statement = super().generate_glsl_dynamic_resource_call_return_statement(
            expr,
            indent,
        )
        if direct_statement is not None:
            return direct_statement

        nested_info = self.webgl_nested_dynamic_sampler_expression_info(expr)
        if nested_info is None:
            return None

        temp_name, code = self.webgl_generate_nested_dynamic_sampler_prefix(
            nested_info,
            indent,
        )
        rendered_expr = self.webgl_render_expression_with_replacement(
            expr,
            nested_info["call"],
            temp_name,
            self.current_function_return_type,
        )
        indent_str = "    " * indent
        code += f"{indent_str}return {rendered_expr};\n"
        return code

    def should_emit_stage_io_layout(self, stage_name, direction):
        normalized_stage = normalize_stage_name(stage_name)
        if (
            normalized_stage == "fragment"
            and direction == "in"
            or normalized_stage == "vertex"
            and direction == "out"
        ):
            return False
        return super().should_emit_stage_io_layout(stage_name, direction)

    def stage_local_interface_linked_name(self, node, direction, stage_name):
        return es300_linked_varying_name(
            self,
            node,
            direction,
            stage_name,
            self.webgl_program_identifier_names,
            self.resource_node_name(node, ""),
        )

    def vertex_output_member_name(self, member):
        output_name = super().vertex_output_member_name(member)
        if self.is_vertex_builtin_output(output_name):
            return output_name
        linked_name = es300_linked_varying_name(
            self,
            member,
            "out",
            "vertex",
            self.webgl_program_identifier_names,
            member.name,
        )
        return linked_name or output_name

    def fragment_input_member_name(self, member, struct_name):
        input_name = super().fragment_input_member_name(member, struct_name)
        if input_name is None:
            return None
        linked_name = es300_linked_varying_name(
            self,
            member,
            "in",
            "fragment",
            self.webgl_program_identifier_names,
            member.name,
        )
        return linked_name or input_name

    def generate_program(self, ast, target_stage=None):
        target_stage = requested_stage_name(target_stage)
        self.webgl_program_identifier_names = program_identifier_names(ast)
        self.validate_webgl_stage_support(ast, target_stage)
        buffer_textures = buffer_texture_records(ast)
        self.webgl_buffer_texture_names = {
            record["uniform"] for record in buffer_textures
        }
        widen_one_dimensional_textures(ast)
        lower_es_level_clamps(ast, "webgl")
        lower_es_level_queries(ast)
        lower_es_shadow_offsets(ast)
        drop_early_tests(ast)
        if target_stage is not None:
            ast = without_unused_resources(ast, self.is_unsupported_webgl_resource)
        supported_ast = self.webgl_supported_stage_ast(ast, target_stage)
        supported_ast = without_unused_resources(
            supported_ast, self.is_unsupported_webgl_resource
        )
        self.webgl_subgroup_barrier_helpers = (
            self.collect_webgl_subgroup_barrier_helpers(supported_ast)
        )
        self.validate_webgl_resource_support(supported_ast)
        codegen_ast = ast if target_stage is not None else supported_ast
        code = super().generate_program(
            codegen_ast,
            target_stage=target_stage,
        )
        code = self._with_default_precision(code)
        return with_buffer_texture_header(
            code, buffer_textures, self.glsl_global_identifier_name
        )

    def collect_webgl_subgroup_barrier_helpers(self, ast):
        # A function local to one stage cannot shadow a barrier in another
        # stage. The shared GLSL return-type table includes both stages.
        barrier_names = self.GLSL_SUBGROUP_BARRIER_FUNCTIONS
        helpers = {
            None: {
                function.name
                for function in ast.functions
                if function.name in barrier_names
                and not self.webgl_function_stage_name(function)
            }
        }
        for stage_type, stage in ast.stages.items():
            names = barrier_names.intersection(
                function.name for function in stage.local_functions
            )
            if names:
                helpers.setdefault(normalize_stage_name(stage_type), set()).update(
                    names
                )
        return helpers

    def combined_fragment_input_member_name(self, input_name):
        # Guarded WebGL sections are compiled per stage, so varyings must link by name.
        return input_name

    def validate_webgl_resource_support(self, ast):
        for node in self.walk_ast(ast):
            self.validate_webgl_node_resource_support(node)

    def is_unsupported_webgl_resource(self, node):
        if getattr(node, "name", None) in self.webgl_buffer_texture_names:
            # The source has a buffer there, so the host does not expect a texture that the output does not read.
            return True
        try:
            self.validate_webgl_node_resource_support(node)
        except WebGLLoweringRefused:
            return True
        return False

    def validate_webgl_node_resource_support(self, node):
        if isinstance(node, FunctionCallNode):
            self.validate_webgl_function_call_support(self.function_call_name(node))
            return

        node_type = self.resource_node_type(node)
        pointer_buffer_type = self.pointer_buffer_structured_type(node, node_type)
        if pointer_buffer_type is not None:
            node_type = pointer_buffer_type

        if self.is_webgl_glsl_buffer_block_node(node):
            raise webgl_refusal(
                "WebGL target does not support GLSL buffer block resource "
                f"'{self.resource_node_name(node, '<unnamed>')}'"
            )
        if self.is_structured_buffer_type(node_type):
            raise webgl_refusal(
                "WebGL target does not support storage buffer resource "
                f"'{self.resource_node_name(node, '<unnamed>')}' "
                f"({self.structured_buffer_type_name(node_type)})"
            )
        if self.is_storage_image_type(node_type):
            raise webgl_refusal(
                "WebGL target does not support storage image resource "
                f"'{self.resource_node_name(node, '<unnamed>')}' "
                f"({self.type_name_string(self.resource_base_type(node_type))})"
            )
        sampled_type = self.sampled_image_type(node_type)
        sampled_base_type = self.map_type(self.resource_base_type(sampled_type))
        if sampled_base_type not in self.UNSUPPORTED_SAMPLED_RESOURCE_TYPES:
            # A separate texture (HLSL TextureCubeArray) is written as its combined type.
            sampled_base_type = combined_texture_type(
                self.map_type(self.resource_base_type(node_type))
            )
        if sampled_base_type in self.UNSUPPORTED_SAMPLED_RESOURCE_TYPES:
            raise webgl_refusal(
                "WebGL target does not support sampled resource "
                f"'{self.resource_node_name(node, '<unnamed>')}' "
                f"({sampled_base_type})"
            )

    def is_webgl_glsl_buffer_block_node(self, node):
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(node, "qualifiers", []) or []
        }
        if "buffer" in qualifiers:
            return True
        for attr in getattr(node, "attributes", []) or []:
            attr_name = getattr(attr, "name", None)
            if attr_name and str(attr_name).lower() == "glsl_buffer_block":
                return True
        return False

    def structured_buffer_block_declaration(
        self, vtype, name, binding, array_size=None, node=None
    ):
        raise webgl_refusal(
            "WebGL target does not support storage buffer resource "
            f"'{name}' ({self.structured_buffer_type_name(vtype)})"
        )

    def glsl_buffer_block_declaration(
        self, node, vtype, name, binding, array_suffix=""
    ):
        raise webgl_refusal(
            f"WebGL target does not support GLSL buffer block resource '{name}'"
        )

    def validate_webgl_stage_support(self, ast, target_stage=None):
        normalized_target_stage = normalize_stage_name(target_stage)
        if normalized_target_stage:
            stages = {normalized_target_stage}
        else:
            stages = self.webgl_stage_names(ast)

        unsupported = sorted(stages & self.UNSUPPORTED_STAGE_NAMES)
        if unsupported:
            supported = stages & self.SUPPORTED_STAGE_NAMES
            if supported:
                return
            raise StageUnsupportedError(
                "webgl",
                "WebGL",
                unsupported,
                "WebGL 2 (GLSL ES 3.00) has only vertex and fragment shaders",
            )

    def webgl_stage_names(self, ast):
        stages = set()
        for func in getattr(ast, "functions", []) or []:
            stage_name = self.webgl_function_stage_name(func)
            if stage_name:
                stages.add(stage_name)
        for stage_type in getattr(ast, "stages", {}) or {}:
            stage_name = normalize_stage_name(stage_type)
            if stage_name:
                stages.add(stage_name)
        return stages

    def webgl_supported_stage_ast(self, ast, target_stage=None):
        target_stage = normalize_stage_name(target_stage)
        filtered = copy(ast)
        filtered.functions = [
            func
            for func in getattr(ast, "functions", []) or []
            if self.should_emit_webgl_function(func, target_stage)
        ]
        filtered.stages = StageMap()
        for stage_type, stage in (getattr(ast, "stages", {}) or {}).items():
            if self.should_emit_webgl_stage(stage_type, target_stage):
                filtered.stages.append(stage_type, stage)
        return filtered

    def should_emit_webgl_function(self, func, target_stage=None):
        stage_name = self.webgl_function_stage_name(func)
        if not stage_name:
            return True
        if stage_name in self.UNSUPPORTED_STAGE_NAMES:
            return False
        if target_stage is not None:
            return stage_name == target_stage
        return stage_name in self.SUPPORTED_STAGE_NAMES

    def should_emit_webgl_stage(self, stage_type, target_stage=None):
        stage_name = normalize_stage_name(stage_type)
        if stage_name in self.UNSUPPORTED_STAGE_NAMES:
            return False
        if target_stage is not None:
            return stage_name == target_stage
        return stage_name in self.SUPPORTED_STAGE_NAMES

    def webgl_function_stage_name(self, func):
        qualifiers = list(getattr(func, "qualifiers", []) or [])
        qualifier = getattr(func, "qualifier", None)
        if qualifier:
            qualifiers.append(qualifier)
        for entry in qualifiers:
            stage_name = normalize_stage_name(entry)
            if stage_name in STAGE_QUALIFIER_NAMES:
                return stage_name
        for attr in getattr(func, "attributes", []) or []:
            stage_name = normalize_stage_name(getattr(attr, "name", ""))
            if stage_name in STAGE_QUALIFIER_NAMES:
                return stage_name
        return None

    def _with_default_precision(self, code):
        lines = code.splitlines()
        if not lines:
            return code

        existing_precision = {
            "float": any(
                line.strip().startswith("precision ")
                and line.strip().endswith(" float;")
                for line in lines
            ),
            "int": any(
                line.strip().startswith("precision ") and line.strip().endswith(" int;")
                for line in lines
            ),
        }
        precision_lines = [
            line
            for scalar_kind, line in self.DEFAULT_PRECISION_LINES
            if not existing_precision[scalar_kind]
        ]
        if not precision_lines:
            return code

        insert_at = next(
            (
                index + 1
                for index, line in enumerate(lines)
                if line.startswith("#version")
            ),
            0,
        )
        while insert_at < len(lines) and lines[insert_at].startswith("#extension"):
            insert_at += 1
        lines[insert_at:insert_at] = precision_lines
        return "\n".join(lines) + ("\n" if code.endswith("\n") else "")
