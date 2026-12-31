"""Slang rendering of CrossGL function-call expressions."""

from ..ast import (
    AssignmentNode,
    BinaryOpNode,
    FunctionCallNode,
    LiteralNode,
    MemberAccessNode,
    UnaryOpNode,
)
from ..semantics.hub_types import call_name
from .enum_utils import (
    generate_enum_constructor_call,
    generic_type_parts,
)
from .generic_function_utils import (
    generate_numeric_trait_method_call,
    generate_static_generic_numeric_call,
    generic_function_call_name,
    generic_function_value_arguments,
    reject_unresolved_generic_function_call,
)
from .signed_input_reads import plain_signed_input
from .slang_binary64_math import slang_binary64_math_refusal
from .slang_buffer_lengths import (
    slang_glsl_buffer_block_length,
    slang_structured_buffer_length,
)
from .slang_buffer_out_arguments import slang_buffer_out_argument_refusal
from .slang_byte_address_words import slang_byte_address_atomic_call
from .slang_constant_references import slang_constant_arguments
from .slang_core_functions import generate_slang_core_function_call
from .slang_device_memory import slang_coherent_load, slang_device_memory_call
from .slang_frexp_modf import generate_slang_frexp_modf_call
from .slang_shader_clocks import generate_slang_shader_clock_call
from .slang_texture_residency import (
    slang_texture_lod_clamp_call,
    slang_texture_residency_call,
    slang_texture_resident_call,
)
from .slang_value_calls import (
    generate_slang_double_word_call,
    generate_slang_sincos_call,
    slang_array_constructor_type,
    slang_empty_value_constructor,
)
from .slang_value_resizes import slang_resize_constructor
from .slang_vertex_id import slang_vertex_index
from .slang_wave_shuffles import (
    as_type_target,
)
from .texture_lod_clamp import is_texture_lod_clamp_operation
from .texture_residency import TEXTURE_RESIDENCY_OPERATION, TEXTURE_RESIDENT_OPERATION


class SlangCallExpressionMixin:
    """Function-call member of ``SlangCodeGen.generate_expression``."""

    def slang_matrix_select_value_has_side_effects(self, value):
        """Whether lowering ``value`` to a conditional arm could skip an effect.

        Every call counts as side-effecting except a call to a user function
        with no side effects; its arguments are still walked, so a side effect
        nested inside them still refuses.
        """
        pure_user_functions = getattr(self, "pure_user_function_names", frozenset())
        return any(
            (
                isinstance(item, FunctionCallNode)
                and call_name(item) not in pure_user_functions
            )
            or isinstance(item, AssignmentNode)
            or (
                isinstance(item, UnaryOpNode)
                and str(getattr(item, "op", "")) in {"++", "--"}
            )
            for item in self.walk_ast(value)
        )

    def slang_tuple_or_hash_call(self, name, args):
        """Validate Slang tuple and string calls before passing them to slangc."""
        if name == "getStringHash":
            if not (
                len(args) == 1
                and isinstance(args[0], LiteralNode)
                and getattr(args[0].literal_type, "name", None) == "string"
            ):
                return self.refuse_lowering(
                    "Slang getStringHash requires a string literal", "0"
                )
        elif name == "concat":
            if len(args) != 2 or any(
                self.is_scalar_value_type(self.expression_result_type(arg))
                for arg in args
            ):
                return self.refuse_lowering("Slang concat requires two tuples", "0")
        elif name == "Tuple" or name.startswith("Tuple<"):
            _, members = generic_type_parts(name)
            # slangc accepts a copy constructor. It can crash on a single
            # scalar passed as the initializer for a multi-element tuple.
            if name == "Tuple" or (
                len(args) != len(members)
                and not (
                    len(args) == 1
                    and self.convert_type(self.expression_result_type(args[0]))
                    == self.convert_type(name)
                )
            ):
                return self.refuse_lowering(
                    f"Slang {name} requires one value per member or a matching tuple",
                    "0",
                )
        rendered = (self.generate_expression_without_expected(arg) for arg in args)
        return f"{self.convert_type(name)}({', '.join(rendered)})"

    def generate_slang_function_call_expression(
        self,
        node,
    ):
        """Render a function call."""
        if node.annotations.get("slang_vertex_index"):
            return slang_vertex_index(self, node)
        node = slang_constant_arguments(self, self.slang_precise_bit_cast(node))
        func_expr = getattr(node, "function", None)
        if func_expr is None:
            func_expr = node.name
        clock_name = getattr(func_expr, "name", func_expr)
        if isinstance(clock_name, str) and clock_name not in self.user_function_names:
            clock_call = generate_slang_shader_clock_call(
                self, clock_name, getattr(node, "args", None)
            )
            if clock_call is not None:
                return clock_call
        if getattr(node, "slang_coherent_vector", None):
            return slang_coherent_load(self, node)
        ray_query_call = self.slang_ray_query_call_parts(node)
        if ray_query_call is not None:
            operation, query_expr, args = ray_query_call
            return self.generate_slang_ray_query_expression(operation, query_expr, args)
        ray_tracing_call = self.slang_ray_tracing_call_parts(node)
        if ray_tracing_call is not None:
            operation, args = ray_tracing_call
            return self.generate_slang_ray_tracing_call_expression(operation, args)
        bit_cast_type = as_type_target(getattr(func_expr, "name", func_expr))
        call_arguments = getattr(node, "arguments", getattr(node, "args", [])) or []
        if self.slang_dynamic_objects.handles(clock_name, self.user_function_names):
            return self.slang_dynamic_objects.call(self, clock_name, call_arguments)
        device_memory = slang_device_memory_call(self, clock_name, call_arguments)
        if device_memory is not None:
            return device_memory
        if bit_cast_type is not None and len(call_arguments) == 1:
            return (
                f"bit_cast<{self.convert_type(bit_cast_type)}>"
                f"({self.generate_expression(call_arguments[0])})"
            )
        if hasattr(func_expr, "name") and getattr(func_expr, "name", None):
            callee = func_expr.name
        elif isinstance(func_expr, str):
            callee = func_expr
        else:
            callee = self.generate_expression(func_expr)
        if (
            isinstance(callee, str)
            and (
                callee in {"getStringHash", "makeTuple", "concat", "Tuple"}
                or callee.startswith("Tuple<")
            )
            and callee not in self.user_function_names
            and callee.partition("<")[0] not in self.user_struct_names
        ):
            return self.slang_tuple_or_hash_call(callee, node.args)
        if (
            callee == "select"
            and callee not in self.user_function_names
            and len(node.args) == 3
            and all(
                self.is_matrix_value_type(self.expression_result_type(argument))
                for argument in node.args[:2]
            )
        ):
            false_value, true_value, condition = node.args
            condition_is_matrix_comparison = (
                isinstance(condition, BinaryOpNode)
                and str(getattr(condition, "op", getattr(condition, "operator", "")))
                in {"<", ">", "<=", ">=", "==", "!="}
                and any(
                    self.is_matrix_value_type(self.expression_result_type(operand))
                    for operand in (condition.left, condition.right)
                )
            )
            if (
                self.convert_type(self.expression_result_type(condition)) != "bool"
                or condition_is_matrix_comparison
            ):
                return self.refuse_lowering(
                    "matrix select condition must be a scalar bool",
                    self.generate_expression(false_value),
                )
            if any(
                self.slang_matrix_select_value_has_side_effects(value)
                for value in (false_value, true_value)
            ):
                return self.refuse_lowering(
                    "matrix select evaluates both value arguments, but a "
                    "conditional expression would skip one side-effecting argument",
                    self.generate_expression(false_value),
                )
            return (
                f"({self.generate_expression(condition)} ? "
                f"{self.generate_expression(true_value)} : "
                f"{self.generate_expression(false_value)})"
            )
        numeric_trait_call = generate_numeric_trait_method_call(
            self,
            func_expr,
            node.args,
        )
        if numeric_trait_call is not None:
            return numeric_trait_call
        static_generic_call = generate_static_generic_numeric_call(self, callee)
        if static_generic_call is not None:
            return static_generic_call
        specialized_callee = generic_function_call_name(self, callee, node.args)
        user_call_args = node.args
        if specialized_callee is not None:
            # Leading type arguments, as in bump(vec2, w, w), select the specialization; they are not passed.
            user_call_args = generic_function_value_arguments(self, callee, node.args)
            callee = specialized_callee
        else:
            reject_unresolved_generic_function_call(self, callee, "Slang")
        synchronization_call = self.generate_slang_synchronization_call(
            callee, node.args, statement_context=False
        )
        if synchronization_call is not None:
            return synchronization_call
        if callee not in self.user_function_names:
            glsl_block_atomic_call = self.generate_glsl_buffer_block_atomic_call(
                callee, node.args
            )
            if glsl_block_atomic_call is not None:
                return glsl_block_atomic_call
            byte_address_atomic = slang_byte_address_atomic_call(
                self, callee, node.args
            )
            if byte_address_atomic is not None:
                return byte_address_atomic
            if (
                self.current_expression_expected_type is not None
                and node is not self.slang_expected_value_node
            ):
                # An operand of a larger expression keeps its own type: ``vec2 c = textureSize(t, 0) / 2`` divides
                # integers.
                return self.generate_expression_without_expected(node)
            if is_texture_lod_clamp_operation(callee):
                return slang_texture_lod_clamp_call(self, callee, node.args, node)
            if callee == TEXTURE_RESIDENCY_OPERATION:
                return slang_texture_residency_call(self, node.args, node)
            if callee == TEXTURE_RESIDENT_OPERATION:
                return slang_texture_resident_call(self, node.args, node)
            resource_call = self.generate_resource_call(
                callee,
                node.args,
                statement_context=self.is_direct_statement_expression(node),
            )
            if resource_call is not None:
                return resource_call
        if isinstance(func_expr, MemberAccessNode):
            geometry_stream_call = self.generate_slang_geometry_stream_member_call(
                func_expr,
                node.args,
                statement_context=self.is_direct_statement_expression(node),
            )
            if geometry_stream_call is not None:
                return geometry_stream_call
            block_length = slang_glsl_buffer_block_length(self, func_expr, node.args)
            if block_length is not None:
                return block_length
            buffer_length = slang_structured_buffer_length(self, func_expr, node.args)
            if buffer_length is not None:
                return buffer_length
            resource_member_call = self.generate_resource_member_call(
                func_expr,
                node.args,
                statement_context=self.is_direct_statement_expression(node),
            )
            if resource_member_call is not None:
                return resource_member_call
        if callee == "mix" and callee not in self.user_function_names:
            bool_mix = self.generate_bool_mix_call(node.args)
            if bool_mix is not None:
                return bool_mix
        if (
            callee == "mod"
            and len(node.args) == 2
            and callee not in self.user_function_names
        ):
            left = self.generate_expression(node.args[0])
            right = self.generate_expression(node.args[1])
            return self.generate_slang_mod_expression(left, right)
        if (
            callee == "select"
            and len(node.args) == 3
            and callee not in self.user_function_names
        ):
            # CrossGL select(a, b, c) is MSL's (MSL 6.4): c ? b : a per component. Slang's select is HLSL's
            # select(cond, trueValue, falseValue). Both evaluate every argument.
            false_value, true_value, condition = node.args
            args = ", ".join(
                self.generate_expression_without_expected(argument)
                for argument in (condition, true_value, false_value)
            )
            return f"select({args})"
        if callee == "sincos" and callee not in self.user_function_names:
            sincos_call = generate_slang_sincos_call(self, node.args)
            if sincos_call is not None:
                return sincos_call
        if isinstance(callee, str) and callee not in self.user_function_names:
            double_word_call = generate_slang_double_word_call(self, callee, node.args)
            if double_word_call is not None:
                return double_word_call
            binary64_refusal = slang_binary64_math_refusal(self, callee, node.args)
            if binary64_refusal is not None:
                return binary64_refusal
        if callee == "inverse" and callee not in self.user_function_names:
            if len(node.args) != 1:
                fallback_type = self.current_expression_expected_type or "float"
                return self.refuse_lowering(
                    "Slang inverse: requires one argument",
                    self.zero_value_for_type(fallback_type),
                )
            return self.generate_slang_matrix_inverse_call(node.args[0])
        if (
            callee in {"matrixCompMult", "outerProduct"}
            and callee not in self.user_function_names
        ):
            return self.generate_slang_matrix_builtin_call(callee, node.args)
        if callee == "lambda" and callee not in self.user_function_names:
            lambda_expr = self.generate_lambda_expression(node.args)
            if lambda_expr is not None:
                return lambda_expr
            # Written as a call, ``lambda(...)`` would name a function no Slang module declares.
            return self.refuse_lowering(
                "lambda: Slang lambda expressions take typed parameters "
                "(`(int x) => x + 1`); this lambda's parameters or body "
                "have no Slang spelling",
                "lambda()",
            )
        enum_constructor = generate_enum_constructor_call(self, callee, node.args)
        if enum_constructor is not None:
            return enum_constructor
        if (
            isinstance(callee, str)
            and callee in self.user_struct_names
            and callee not in self.user_function_names
        ):
            args = self.generate_struct_constructor_arguments(callee, node.args)
            return f"{self.convert_type(callee)}({args})"
        if isinstance(callee, str) and callee not in self.user_function_names:
            resize = slang_resize_constructor(self, callee, node.args)
            if resize is not None:
                return resize
            matrix_constructor = self.hlsl_matrix_orientation.constructor(
                callee,
                node.args,
                lambda arg: self.generate_expression_with_expected(arg, None),
            )
            if matrix_constructor is not None:
                return matrix_constructor
        bitcast_callee = self.slang_bitcast_intrinsic_callee(callee)
        if isinstance(callee, str) and callee in self.user_function_names:
            buffer_argument_refusal = slang_buffer_out_argument_refusal(self, node)
            if buffer_argument_refusal is not None:
                return buffer_argument_refusal
            args = self.generate_user_function_arguments(callee, user_call_args)
        elif bitcast_callee is not None:
            args = ", ".join(
                [self.generate_expression_without_expected(arg) for arg in node.args]
            )
        else:
            # The call's own expected type says nothing about its operands.
            args = ", ".join(
                [self.generate_expression_without_expected(arg) for arg in node.args]
            )
        callee = self.convert_type(callee)
        if len(node.args) == 1 and callee in {"int", "uint", "float", "asuint"}:
            args = plain_signed_input(node.args[0], args)
        if (
            callee == "saturate"
            and len(node.args) == 1
            and callee not in self.user_function_names
        ):
            return f"clamp({args}, 0.0, 1.0)"
        if (
            callee == "atan"
            and len(node.args) == 2
            and callee not in self.user_function_names
        ):
            callee = "atan2"
        if callee not in self.user_function_names:
            bit_query = self.generate_slang_bit_query_call(callee, node.args, args)
            if bit_query is not None:
                return bit_query
            core_call = generate_slang_core_function_call(self, callee, node.args)
            if core_call is not None:
                return core_call
            converted = generate_slang_frexp_modf_call(self, callee, node.args)
            if converted is not None:
                return converted
            callee = self.slang_callee_name(callee)
            if not node.args:
                zero_value = slang_empty_value_constructor(callee)
                if zero_value is not None:
                    return zero_value
            callee = slang_array_constructor_type(callee)
        return f"{callee}({args})"
