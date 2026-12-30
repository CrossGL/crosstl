"""Slang rendering of the CrossGL expression nodes that need more than one step: array accesses and literals, member accesses, constructors, and unary and ternary operators."""

import re

from ..ast import (
    BinaryOpNode,
    IdentifierNode,
    MemberAccessNode,
)
from .c_family_operands import (
    postfix_operand,
    prefix_unary_operand,
)
from .enum_utils import (
    generate_enum_constructor_expression,
)
from .generic_struct_utils import (
    named_struct_constructor_arguments,
)
from .hlsl_buffer_block_reference_arguments import hlsl_buffer_block_reference_access
from .hlsl_matrix_column_writes import slang_column_increment
from .slang_constant_references import slang_constant_index, slang_constant_value
from .slang_cull_distance import (
    slang_cull_distance_argument,
    slang_is_scalar_cull_distance_member,
)
from .slang_value_calls import (
    slang_array_constructor_type,
    slang_empty_value_constructor,
)
from .slang_value_resizes import slang_resize_constructor

_NUMBER_VECTOR = re.compile(
    r"(?:u?int|half|float|double)(?P<lanes>[234])|vector<(?!bool)\w+, (?P<count>[234])>"
)

HIT_TRIANGLE_VERTEX_POSITIONS = "gl_HitTriangleVertexPositionsEXT"


class SlangExpressionNodeMixin:
    """Per-node members of ``SlangCodeGen.generate_expression``."""

    def generate_slang_array_access_expression(
        self,
        node,
    ):
        """Render an array access: a hull output alias, a GLSL buffer block load, a matrix subscript or a plain subscript."""
        hull_output_alias = self.slang_hull_output_array_alias(node)
        if hull_output_alias is not None:
            return hull_output_alias
        node = slang_constant_index(self, node)
        block_load = self.generate_glsl_buffer_block_array_load(node)
        if block_load is not None:
            return block_load
        array_expr = getattr(node, "array", getattr(node, "array_expr", None))
        index_expr = getattr(node, "index", getattr(node, "index_expr", None))
        matrix_access = self.hlsl_matrix_orientation.subscript(array_expr, index_expr)
        if matrix_access is not None:
            return matrix_access
        # The index is not the element either: a float target does not make the index a float.
        previous_expected_type = self.current_expression_expected_type
        self.current_expression_expected_type = None
        try:
            index = self.format_array_access_index(index_expr)
        finally:
            self.current_expression_expected_type = previous_expected_type
        if (
            isinstance(array_expr, IdentifierNode)
            and array_expr.name == HIT_TRIANGLE_VERTEX_POSITIONS
        ):
            # GL_EXT_ray_tracing_position_fetch's array; Slang reads one vertex position at a time.
            return f"HitTriangleVertexPosition({index})"
        # The subscript's expected type is the element's, not the subscripted value's: ``textureLod(...)[0]``
        # stored to a float reads a float4.
        array = postfix_operand(self.generate_expression_without_expected(array_expr))
        if self.slang_storage_array_elements.is_wrapped_buffer_type(
            self.type_name_string(self.expression_result_type(array_expr))
        ):
            return f"{array}[{index}].v"
        return f"{array}[{index}]"

    def generate_slang_array_literal_expression(
        self,
        node,
    ):
        """Render an array literal."""
        expected_element_type = self.array_literal_element_expected_type(
            self.current_expression_expected_type
        )
        elements = ", ".join(
            (
                self.generate_expression_with_expected(element, expected_element_type)
                if expected_element_type is not None
                else self.generate_expression(element)
            )
            for element in node.elements
        )
        return f"{{{elements}}}"

    def generate_slang_member_access_expression(
        self,
        node,
    ):
        """Render a member access."""
        hull_output_alias = self.slang_hull_output_member_alias(node)
        if hull_output_alias is not None:
            return hull_output_alias
        block_load = self.generate_glsl_buffer_block_member_load(node)
        if block_load is not None:
            return block_load
        object_type = self.expression_result_type(node.object)
        member_info = self.slang_lowered_struct_resource_member_info(
            object_type, node.member
        )
        if member_info is not None:
            if not isinstance(node.object, (IdentifierNode, MemberAccessNode)):
                # One global per member stands for a single structure; an element of an array or buffer of them
                # (Metal's ``slots[k].tex``) would lose its index.
                return self.refuse_lowering(
                    f"Slang structure resource member '{object_type}.{node.member}': the generator writes the "
                    "member as one global resource, so an element of an array or buffer of these structures "
                    "has no resource of its own",
                    member_info["global_name"],
                )
            return member_info["global_name"]
        obj = postfix_operand(self.generate_expression_without_expected(node.object))
        if slang_is_scalar_cull_distance_member(self, object_type, node.member):
            return f"{obj}.{node.member}[0]"
        return f"{obj}.{node.member}"

    def generate_slang_constructor_expression(
        self,
        node,
    ):
        """Render a constructor."""
        enum_constructor = generate_enum_constructor_expression(self, node)
        if enum_constructor is not None:
            return enum_constructor
        constructor_type = self.type_name_string(node.constructor_type)
        if node.named_arguments:
            fields = list(self.struct_member_types.get(constructor_type, {}).items())
            arguments = named_struct_constructor_arguments(
                constructor_type, node, fields
            )
            args = ", ".join(
                slang_cull_distance_argument(
                    self,
                    constructor_type,
                    field_name,
                    self.generate_expression_with_expected(arg, field_type),
                )
                for (arg, field_type), (field_name, _) in zip(arguments, fields)
            )
            return f"{self.convert_type(constructor_type)}({args})"
        resize = slang_resize_constructor(self, constructor_type, node.arguments)
        if resize is not None:
            return resize
        matrix_constructor = self.hlsl_matrix_orientation.constructor(
            constructor_type,
            node.arguments,
            lambda arg: self.generate_expression_with_expected(arg, None),
        )
        if matrix_constructor is not None:
            return matrix_constructor
        callee = self.convert_type(constructor_type)
        if not node.arguments:
            # ``vec4{}`` is the zero value; Slang has no empty scalar, vector or matrix constructor.
            zero_value = slang_empty_value_constructor(callee)
            if zero_value is not None:
                return zero_value
        args = ", ".join(self.generate_expression(arg) for arg in node.arguments)
        return f"{slang_array_constructor_type(callee)}({args})"

    def generate_slang_unary_expression(
        self,
        node,
    ):
        """Render a unary operator."""
        if node.op == "*" and self.is_structured_buffer_resource_type(
            self.expression_result_type(node.operand)
        ):
            # ``*name`` of a ``buffer T* name`` is its first element: a structured buffer has no address.
            return f"{postfix_operand(self.generate_expression(node.operand))}[0]"
        if slang_column_increment(self, node) is not None:
            return self.refuse_lowering(
                "Slang writes a dynamic matrix column through a copy of the matrix, and the increment's value is used"
            )
        if node.op in (
            "++",
            "--",
        ) and hlsl_buffer_block_reference_access(self, node.operand):
            return self.refuse_lowering(
                "Slang holds a buffer block as a RWByteAddressBuffer, and the rest of the statement could change "
                "the value of this increment or decrement of one of its elements"
            )
        operand = self.generate_expression(node.operand)
        if self.slang_promotes_unary(node):
            # C promotes a narrow scalar operand to int (``slang_integer_promotion``).
            operand = f"int({operand})"
        elif isinstance(node.operand, BinaryOpNode):
            operand = f"({operand})"
        if getattr(node, "is_postfix", False):
            return f"{postfix_operand(operand)}{node.op}"
        if node.op == "!":
            operand_type = self.expression_result_type(node.operand)
            if self.slang_number_vector_lanes(operand_type):
                # slangc writes ``!`` of a vector of numbers as ``~`` of its bits.
                return f"({postfix_operand(operand)} == {self.convert_type(operand_type)}(0))"
        return f"{node.op}{prefix_unary_operand(node.op, operand)}"

    def slang_number_vector_lanes(self, type_name):
        """The number of components of a vector of integers or floats, or ``None`` for any other type."""
        if type_name is None:
            return None
        found = _NUMBER_VECTOR.fullmatch(str(self.convert_type(type_name)))
        return int(found["lanes"] or found["count"]) if found else None

    def slang_not_type(self, operand_type):
        """The type of ``!`` of an operand: ``bool``, or a vector of as many."""
        lanes = self.slang_number_vector_lanes(operand_type)
        return f"bool{lanes}" if lanes else operand_type

    def generate_slang_ternary_expression(
        self,
        node,
    ):
        """Render a ternary operator."""
        bool_vector_select = self.generate_bool_vector_select_expression(
            node.condition, node.true_expr, node.false_expr
        )
        if bool_vector_select is not None:
            self.slang_precise_lowered_condition(node.condition)
            return bool_vector_select
        condition = self.slang_precise_condition(
            node.condition, self.generate_expression_without_expected(node.condition)
        )
        if self.slang_promotes_arms(node):
            true_expr, false_expr = (
                f"int({self.generate_expression_without_expected(arm)})"
                for arm in (node.true_expr, node.false_expr)
            )
        elif self.current_expression_expected_type is not None:
            true_expr = self.generate_expression_with_expected(
                node.true_expr, self.current_expression_expected_type
            )
            false_expr = self.generate_expression_with_expected(
                node.false_expr, self.current_expression_expected_type
            )
        else:
            true_expr = self.generate_expression(node.true_expr)
            false_expr = self.generate_expression(node.false_expr)
        true_expr, false_expr = self.slang_arms_beside_bool(node, true_expr, false_expr)
        true_expr = slang_constant_value(self, node.true_expr, true_expr)
        false_expr = slang_constant_value(self, node.false_expr, false_expr)
        return f"({condition} ? {true_expr} : {false_expr})"
