"""Opt-in HLSL binary32 products, including signed underflow and independently rounded results."""

from crosstl.translator.fused_math import FMA_HELPER_KEYS, binary32_fma_support
from crosstl.translator.refusals import DirectXSourceRefusal

from .DirectxAst import VariableNode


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
        if not self.product_widths:
            return ""
        if {"asfloat", "asuint"} & self.source_function_names:
            raise HLSLProductError(
                "A profiled HLSL product needs the asfloat and asuint intrinsics"
            )
        names = {key: self.product_name(key) for key in FMA_HELPER_KEYS}
        scalar = self.product_name("float")
        flush = (
            "true" if self.binary32_multiplication_profile == "rne-flush" else "false"
        )
        # Adding zero of the product's sign preserves signed zero and
        # reduces the fused operation to one correctly rounded product.
        code = binary32_fma_support(names) + f"""
float {scalar}(float a, float b) {{
    uint left = asuint(a);
    uint right = asuint(b);
    uint zero = (left ^ right) & 0x80000000u;
    return asfloat({names["bits"]}(left, right, zero, {flush}));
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
