"""Opt-in HLSL binary32 products, including signed underflow and independently rounded results."""

from crosstl.translator.fused_math import (
    binary32_halving_call,
    binary32_halving_support,
    binary32_product_support,
)
from crosstl.translator.refusals import DirectXSourceRefusal

from .DirectxAst import UnaryOpNode, VariableNode


class HLSLProductError(DirectXSourceRefusal):
    """A product cannot be covered by the selected binary32 profile."""

    code = "project.translate.hlsl-multiplication-profile-unsupported"


class HLSLProductMixin:
    """Use scalar integer arithmetic only for explicitly requested runtime products."""

    def reset_products(self):
        self.product_names = {}
        self.product_widths = set()

    def product_type(self, expr):
        """The converted binary32 shape, excluding matrix and compile-time operations."""
        args = (expr.left, expr.right)
        if self.constant_initializer_depth or all(
            self.is_hlsl_constant_expression(arg) for arg in args
        ):
            return None
        if any(self.matrix_expression_shape(arg) is not None for arg in args):
            return None
        shapes = [self.precise_operand_type(arg) for arg in args]
        families = {family for family, _ in shapes}
        if "double" in families:
            return None
        if None in families:
            raise HLSLProductError(
                "Cannot determine the operand types for a profiled HLSL product"
            )
        if "float" not in families:
            return None
        widths = {width for _, width in shapes}
        widths.discard(1)
        if len(widths) > 1 or not widths <= {2, 3, 4}:
            raise HLSLProductError(
                "A profiled HLSL product needs matching vector widths or a scalar"
            )
        return f"vec{next(iter(widths))}" if widths else "float"

    def product_name(self, suffix):
        name = self.product_names.get(suffix)
        if name is None:
            name = "crosstl_hlsl_product_" + suffix
            while name in self.integer_helper_reserved_names:
                name += "_"
            self.product_names[suffix] = name
        return name

    def product_call(self, expr, value_type, left, right):
        if value_type == "float":
            for literal, other in ((expr.right, left), (expr.left, right)):
                negative = isinstance(literal, UnaryOpNode) and literal.op == "-"
                if negative:
                    literal = literal.operand
                if isinstance(literal, float) and literal == 0.5:
                    return binary32_halving_call(
                        self.product_name("halve"), other, negative=negative
                    )
        self.product_widths.add(value_type)
        left = self.precise_argument(expr.left, left, value_type)
        right = self.precise_argument(expr.right, right, value_type)
        return f"{self.product_name(value_type)}({left}, {right})"

    def compound_product(self, expr, is_main):
        value_type = self.product_type(expr)
        if value_type is None:
            return None
        # A simple identifier has no evaluation effects. Avoid reading an
        # address twice or moving an aliased update across the old value.
        if (
            not isinstance(expr.left, (str, VariableNode))
            or self.precise_operand_type(expr.left)
            != ("float", self.precise_type_width(value_type))
            or self.integer_expression_has_effects(expr.right)
        ):
            raise HLSLProductError(
                "A profiled HLSL *= needs a simple float destination and a side-effect-free operand"
            )
        left = self.generate_expression(expr.left, is_main)
        right = self.generate_expression(expr.right, is_main)
        return f"{left} = {self.product_call(expr, value_type, left, right)}"

    def generate_product_helpers(self):
        halve = self.product_names.get("halve")
        if not self.product_widths and not halve:
            return ""
        if {"asfloat", "asuint"} & self.source_function_names:
            raise HLSLProductError(
                "A profiled HLSL product needs the asfloat and asuint intrinsics"
            )
        flush = self.binary32_multiplication_profile == "rne-flush"
        code = binary32_halving_support(halve, flush=flush) if halve else ""
        if not self.product_widths:
            return code
        scalar = self.product_name("float")
        bits = self.product_name("bits")
        if not flush and "findMSB" in self.source_function_names:
            raise HLSLProductError("A gradual HLSL product needs the findMSB intrinsic")
        code += binary32_product_support(bits, flush=flush) + f"""
float {scalar}(float a, float b) {{
    return asfloat({bits}(asuint(a), asuint(b)));
}}
"""
        for value_type in sorted(self.product_widths - {"float"}):
            width = self.precise_type_width(value_type)
            lanes = ", ".join(
                f"{scalar}(a.{lane}, b.{lane})" for lane in "xyzw"[:width]
            )
            code += f"""{value_type} {self.product_name(value_type)}({value_type} a, {value_type} b) {{
    return {value_type}({lanes});
}}
"""
        return code
