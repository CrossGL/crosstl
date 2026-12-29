"""``const`` locals of GLSL output, which older versions keep for constant expressions.

GLSL ES and desktop GLSL before 4.20 accept ``const`` on a local only when its initializer is a constant expression
(section 4.3.3 of both specifications). HLSL, Metal and CrossGL put no such limit on it, so ``const vec3 n =
normalize(normal);`` is written without ``const`` there: the source was checked already, and nothing assigns to it.
"""

import re

from ..ast import (
    ArrayAccessNode,
    BinaryOpNode,
    ConstructorNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    MatchNode,
    MemberAccessNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from .glsl_version_choices import compared_version
from .glsl_version_requirements import GLSLRequirement, parse_version_line

__all__ = ["GLSLConstantLocalsMixin"]

_CONSTRUCTOR = re.compile(
    r"(?:[biud]?vec[234]|d?mat[234](?:x[234])?|float|int|uint|bool)"
)
_COMPUTED_CONST = GLSLRequirement(
    "a const variable with a computed value",
    420,
    None,
    ("GL_ARB_shading_language_420pack",),
)

# GLSL 3.30 and ESSL 3.00, section 4.3.3: built-in calls with constant arguments are constant expressions, except texture lookups.
_CONSTANT_BUILTINS = frozenset(
    {
        "radians", "degrees", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
        "asinh", "acosh", "atanh", "pow", "exp", "log", "exp2", "log2", "sqrt", "inversesqrt",
        "abs", "sign", "floor", "trunc", "round", "roundEven", "ceil", "fract", "mod", "min", "max",
        "clamp", "mix", "step", "smoothstep", "length", "distance", "dot", "cross", "normalize",
        "faceforward", "reflect", "refract", "matrixCompMult", "outerProduct", "transpose",
        "determinant", "inverse", "lessThan", "lessThanEqual", "greaterThan", "greaterThanEqual",
        "equal", "notEqual", "any", "all", "not",
    }
)  # fmt: skip
_MUTATING_OPERATORS = frozenset({"++", "--", "INCREMENT", "DECREMENT", "PRE_INCREMENT"})


class GLSLConstantLocalsMixin:
    """Mixin for the GLSL generators; relies on their tables of local and module names."""

    # The locals of the current function that are constant expressions, by source name.
    glsl_constant_locals = frozenset()

    def glsl_const_local(self, node, qualifiers):
        """Whether the declaration of local ``node`` keeps the ``const`` of its source."""
        name = getattr(node, "name", None)
        initial_value = getattr(node, "initial_value", None)
        constant = "const" in qualifiers and self.glsl_constant_expression(
            initial_value
        )
        self.glsl_constant_locals = self.glsl_constant_locals - {name}
        if constant:
            self.glsl_constant_locals |= {name}
        # No version declares one without a value, and a match expression assigns its value afterwards.
        return constant or (
            "const" in qualifiers
            and initial_value is not None
            and not isinstance(initial_value, MatchNode)
            and self.glsl_computed_const_allowed()
        )

    def glsl_computed_const_allowed(self):
        """Whether this version accepts ``const`` on a variable whose initializer is computed."""
        number, profile = parse_version_line(
            getattr(self, "current_glsl_version_line", None)
        )
        return number is None or _COMPUTED_CONST.satisfied_by(
            compared_version(self, number),
            profile == "es",
            getattr(self, "current_glsl_extensions", ()) or (),
        )

    def glsl_initialized_local(self, node, var_type, declaration):
        value = self.glsl_narrow_compile_time_integer_initializer(
            node, var_type
        ) or self.generate_expression_with_expected(node.initial_value, var_type)
        # A source constant can acquire a user-defined rounding call during
        # lowering. Check the allocated names so literal folds stay constant
        # and a name collision cannot hide the call.
        if node.name in self.glsl_constant_locals and any(
            helper and re.search(rf"\b{re.escape(helper)}\(", value)
            for helper in (
                *self.glsl_half_helper_names.values(),
                *self.glsl_bfloat_helper_names.values(),
                self.glsl_bfloat_integer_helper_name,
            )
        ):
            self.glsl_constant_locals -= {node.name}
            if not self.glsl_computed_const_allowed():
                declaration = declaration.removeprefix("const ")
        return f"{declaration} = {value};"

    def glsl_constant_name(self, name):
        if name in self.local_variable_types and name not in self.glsl_constant_locals:
            return False
        return (
            name in self.glsl_constant_locals
            or name in (getattr(self, "glsl_constant_types", None) or {})
            or name in (getattr(self, "current_compile_time_int_constants", None) or {})
        )

    def glsl_constant_expression(self, expr):
        if expr is None:
            return False
        if isinstance(expr, (int, float, bool)) or isinstance(expr, LiteralNode):
            return True
        if isinstance(expr, str):
            return self.glsl_constant_name(expr)
        if isinstance(expr, (IdentifierNode, VariableNode)):
            return self.glsl_constant_name(getattr(expr, "name", None))
        if isinstance(expr, BinaryOpNode):
            return self.glsl_constant_expression(
                expr.left
            ) and self.glsl_constant_expression(expr.right)
        if isinstance(expr, UnaryOpNode):
            return str(
                expr.op
            ) not in _MUTATING_OPERATORS and self.glsl_constant_expression(expr.operand)
        if isinstance(expr, TernaryOpNode):
            return all(
                self.glsl_constant_expression(part)
                for part in (expr.condition, expr.true_expr, expr.false_expr)
            )
        if isinstance(expr, MemberAccessNode):
            return self.glsl_constant_expression(expr.object_expr)
        if isinstance(expr, ArrayAccessNode):
            return self.glsl_constant_expression(
                expr.array_expr
            ) and self.glsl_constant_expression(expr.index_expr)
        if isinstance(expr, ConstructorNode):
            return all(
                self.glsl_constant_expression(argument)
                for argument in expr.arguments or []
            ) and not getattr(expr, "named_arguments", None)
        if isinstance(expr, FunctionCallNode):
            name = self.function_call_name(expr)
            callee = isinstance(name, str) and (
                _CONSTRUCTOR.fullmatch(name)
                or name in getattr(self, "structs_by_name", {})
                or (
                    name in _CONSTANT_BUILTINS
                    and name not in getattr(self, "function_return_types", {})
                )
            )
            return bool(callee) and all(
                self.glsl_constant_expression(argument)
                for argument in expr.arguments or []
            )
        return False
