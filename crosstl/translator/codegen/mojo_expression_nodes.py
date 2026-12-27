"""Mojo rendering of the CrossGL expression nodes that need more than one step: raw strings, variables, binary operators, member accesses, ternary operators and identifier-like nodes."""

from ..ast import LiteralNode, UnaryOpNode
from ..float_limit_constants import float_limit_constant
from ..refusals import MojoRefusal
from .integer_folding import folded_integer
from .mojo_arithmetic_conversions import (
    common_scalar_dtype,
    is_untyped,
    mojo_scalar_kind,
)
from .mojo_builtin_reads import refuse_mojo_unmapped_builtin
from .mojo_integer_promotion import (
    C_PROMOTING_BINARY_OPERATORS,
    promoted_operand,
)

_COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!="})


def _literal_integer(node):
    """The value of ``node``, which computes with integer literals, else ``None``."""
    if isinstance(node, LiteralNode):
        return node.value if isinstance(node.value, int) else None
    return folded_integer(node, _literal_integer)


class MojoExpressionNodeMixin:
    """Per-node members of ``MojoCodeGen.generate_expression``."""

    def generate_mojo_string_expression(
        self,
        expr,
        target_type,
    ):
        """Render an expression given as a raw string."""
        if expr in self.expression_identifier_replacements:
            return self.expression_identifier_replacements[expr]
        ray_builtin = self.mojo_ray_builtin_expression(expr)
        if ray_builtin is not None and expr not in self.variable_types:
            return ray_builtin
        gpu_builtin = self.mojo_gpu_builtin_expression(expr)
        if gpu_builtin is not None:
            return gpu_builtin
        builtin = self.mojo_builtin_placeholder_expression(expr)
        if builtin is not None:
            return builtin
        mapped_reference = self.map_enum_variant_reference(expr, target_type)
        if mapped_reference != expr:
            return mapped_reference
        refuse_mojo_unmapped_builtin(expr, self.variable_types)
        return self.mojo_identifier(expr)

    def generate_mojo_variable_expression(
        self,
        expr,
    ):
        """Render a variable node."""
        if hasattr(expr, "vtype") and expr.vtype and expr.name:
            if expr.name in self.expression_identifier_replacements:
                return self.expression_identifier_replacements[expr.name]
            ray_builtin = self.mojo_ray_builtin_expression(expr.name)
            if ray_builtin is not None and expr.name not in self.variable_types:
                return ray_builtin
            gpu_builtin = self.mojo_gpu_builtin_expression(expr.name)
            if gpu_builtin is not None:
                return gpu_builtin
            builtin = self.mojo_builtin_placeholder_expression(expr.name)
            if builtin is not None:
                return builtin
            refuse_mojo_unmapped_builtin(expr.name, self.variable_types)
            return self.mojo_identifier(expr.name)
        elif hasattr(expr, "name"):
            if expr.name in self.expression_identifier_replacements:
                return self.expression_identifier_replacements[expr.name]
            ray_builtin = self.mojo_ray_builtin_expression(expr.name)
            if ray_builtin is not None and expr.name not in self.variable_types:
                return ray_builtin
            gpu_builtin = self.mojo_gpu_builtin_expression(expr.name)
            if gpu_builtin is not None:
                return gpu_builtin
            builtin = self.mojo_builtin_placeholder_expression(expr.name)
            if builtin is not None:
                return builtin
            refuse_mojo_unmapped_builtin(expr.name, self.variable_types)
            return self.mojo_identifier(expr.name)
        else:
            return str(expr)

    def generate_mojo_binary_expression(
        self,
        expr,
        target_type,
        target_context,
    ):
        """Render a binary operator."""
        expr = self.mojo_pointer_first(expr)
        matrix_binary = self.generate_matrix_binary_op(expr)
        if matrix_binary is not None:
            return matrix_binary
        comparison = self.generate_vector_comparison(expr)
        if comparison is not None:
            return comparison
        boolean_vector_logical = self.generate_boolean_vector_logical_op(expr)
        if boolean_vector_logical is not None:
            return boolean_vector_logical
        vector_binary = self.generate_vector_binary_op(expr)
        if vector_binary is not None:
            return vector_binary
        numeric_vector_binary = self.generate_numeric_vector_binary_op(
            expr, target_type, target_context
        )
        if numeric_vector_binary is not None:
            return numeric_vector_binary
        op = self.map_operator(expr.op)
        sequenced = self.generate_mojo_short_circuit(expr, op)
        if sequenced is not None:
            return sequenced
        if op in ("/", "%") and is_untyped(expr):
            # Mojo divides literals as Float64 numbers and rounds their remainder down.
            folded = _literal_integer(expr)
            if folded is not None:
                return str(folded) if folded >= 0 else f"({folded})"
        left = self.generate_expression(expr.left)
        right = self.generate_expression(expr.right)
        if op in ("<<", ">>") and is_untyped(expr.left) and not is_untyped(expr.right):
            left = self.mojo_untyped_value(expr.left, left)
        if op in C_PROMOTING_BINARY_OPERATORS:
            left = promoted_operand(self, expr.left, left)
            right = promoted_operand(self, expr.right, right)
            left, right = self.mojo_converted_binary_operands(expr, op, left, right)
        if op in _COMPARISONS and is_untyped(expr.left) and not is_untyped(expr.right):
            left = self.mojo_compared_literal(expr, left)
        return f"({left} {op} {right})"

    def generate_mojo_member_access_expression(
        self,
        expr,
    ):
        """Render a member access."""
        builtin_member = self.generate_builtin_member_access(expr)
        if builtin_member is not None:
            return builtin_member
        obj = self.generate_expression(expr.object)
        enum_variant = self.map_enum_variant_reference(f"{obj}.{expr.member}")
        if enum_variant != f"{obj}.{expr.member}":
            return enum_variant
        obj_type = self.expression_result_type(expr.object)
        obj_struct_type, obj_fields = self.struct_type_name_and_fields(obj_type)
        if obj_struct_type is not None and expr.member in obj_fields:
            member = f"{obj}.{self.mojo_identifier(expr.member)}"
            return self.mojo_member_pointer_read(member, obj_fields[expr.member])
        swizzle_indices = self.get_swizzle_indices(expr.member)
        if swizzle_indices is not None:
            if obj_type is None and any(
                expr.member in fields for fields in self.struct_types.values()
            ):
                # A value of unknown type whose member is both a swizzle and a structure field: reading it as a
                # swizzle would read a vector lane of what may be a structure.
                raise MojoRefusal(
                    f"Mojo member access '{obj}.{expr.member}': the type of '{obj}' is unknown, so "
                    f"'{expr.member}' could be a structure field or a vector swizzle"
                )
            return self.generate_swizzle(
                expr.object, obj, obj_type, expr.member, swizzle_indices
            )
        return f"{obj}.{self.mojo_identifier(expr.member)}"

    def generate_mojo_ternary_expression(
        self,
        expr,
        target_type,
        target_context,
    ):
        """Render a ternary operator."""
        bool_vector_select = self.generate_bool_vector_select_expression(
            expr.condition, expr.true_expr, expr.false_expr
        )
        if bool_vector_select is not None:
            return bool_vector_select
        branch_context = target_context or "ternary expression"
        condition = self.generate_expression(expr.condition)
        self.validate_condition_scalar(expr.condition, "ternary condition")
        sequenced = self.generate_mojo_conditional_statement(
            expr, condition, target_type
        )
        if sequenced is not None:
            return sequenced
        scalars = self.mojo_converted_conditional_branches(expr, target_type)
        if scalars is not None:
            return f"({scalars[0]} if {condition} else {scalars[1]})"
        true_expr = self.generate_expression(
            expr.true_expr, target_type, f"{branch_context} true branch"
        )
        false_expr = self.generate_expression(
            expr.false_expr, target_type, f"{branch_context} false branch"
        )
        true_expr = self.mojo_typed_literal_branch(
            expr.true_expr, true_expr, target_type
        )
        false_expr = self.mojo_typed_literal_branch(
            expr.false_expr, false_expr, target_type
        )
        return f"({true_expr} if {condition} else {false_expr})"

    def mojo_untyped_value(self, node, text):
        """``text``, which computes with literals, as a value of the type CrossGL gives ``node``."""
        dtype = mojo_scalar_kind(self, self.expression_result_type(node))
        return (
            text if dtype is None else f"{self.mojo_dtype_constructor(dtype)}({text})"
        )

    def mojo_compared_literal(self, expr, text):
        """The left side of ``3 < n`` or ``2 + 3 == n``, which Mojo compares with other literals only, as a value."""
        kinds = [
            mojo_scalar_kind(self, self.expression_result_type(side))
            for side in (expr.left, expr.right)
        ]
        if None in kinds:
            return self.mojo_typed_literal_branch(expr.left, text)
        common = common_scalar_dtype(*kinds)
        if common.startswith("DType.uint") and "-" in text:
            # An unsigned constructor takes no negative literal.
            text = f"{self.mojo_dtype_constructor(kinds[0])}({text})"
        return f"{self.mojo_dtype_constructor(common)}({text})"

    def mojo_typed_literal_branch(self, branch, text, target_type=None):
        """Give a numeric literal branch of a conditional expression its CrossGL type.

        Mojo materializes ``1.0 if c else 0.0`` as ``Float64`` and ``1 if c else 0`` as ``Int``, so a literal
        branch is written as a constructor call of the scalar type CrossGL gives it. The constant of an
        enumerator is such a literal, of the enumeration's type or the number type it initializes.
        """
        enum_type = self.enum_constant_types.get(text)
        if enum_type is not None:
            target = mojo_scalar_kind(self, target_type)
            return f"{self.mojo_dtype_constructor(target) if target else enum_type}({text})"
        if isinstance(branch, UnaryOpNode) and branch.op == "-":
            branch = branch.operand
        if not isinstance(branch, LiteralNode) or isinstance(branch.value, (bool, str)):
            return text
        type_name = getattr(getattr(branch, "literal_type", None), "name", None)
        if type_name is None:
            type_name = self.expression_result_type(branch)
        mojo_type = self.map_type(type_name) if type_name else None
        if not mojo_type or not mojo_type.isidentifier():
            return text
        return f"{mojo_type}({text})"

    def mojo_float_limit_constant(self, name):
        """A C or Metal float limit such as ``INFINITY`` or ``FLT_MAX`` as its exact binary32 value.

        Mojo defines none of these names. A finite limit keeps the exact decimal of the C macro and a non-finite one
        is a bit cast of its IEEE 754 encoding. A program variable of the same name is left alone.
        """
        constant = float_limit_constant(name)
        if constant is None or name in self.variable_types:
            return None
        if constant.is_finite:
            return f"Float32({constant.decimal})"
        self.requires_bitcast_import = True
        return f"bitcast[DType.float32](UInt32(0x{constant.bits:08X}))"

    def generate_mojo_identifier_like_expression(
        self,
        expr,
        target_type,
    ):
        """Render a node whose class name contains ``Identifier``."""
        name = getattr(expr, "name", str(expr))
        if name in self.expression_identifier_replacements:
            return self.expression_identifier_replacements[name]
        float_limit = self.mojo_float_limit_constant(name)
        if float_limit is not None:
            return float_limit
        ray_builtin = self.mojo_ray_builtin_expression(name)
        if ray_builtin is not None and name not in self.variable_types:
            return ray_builtin
        gpu_builtin = self.mojo_gpu_builtin_expression(name)
        if gpu_builtin is not None:
            return gpu_builtin
        builtin = self.mojo_builtin_placeholder_expression(name)
        if builtin is not None:
            return builtin
        mapped_reference = self.map_enum_variant_reference(name, target_type)
        if mapped_reference != name:
            return mapped_reference
        refuse_mojo_unmapped_builtin(name, self.variable_types)
        return self.mojo_identifier(name)
