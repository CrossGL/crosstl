"""Products of a double and a float in HLSL's precise functions.

DirectX output passes each product of two 32-bit floats in a precise function through a helper that keeps its rounding.
A product with a ``double`` operand is a ``double``, so it must not go through the helper for floats.
"""

import pytest

import crosstl

SOURCE = """
shader main {
    compute {
        layout(local_size_x = 1) in;
        @precise double scaled(double y, float f) { return 0.5 * (y + (f * f)); }
        @precise dvec2 pair(dvec2 y, float f) { return y * f + f * y; }
        void main(RWStructuredBuffer<double> o @buffer(0)) {
            o[1] = scaled(o[0], 3.0);
            o[2] = pair(dvec2(o[0], o[1]), 2.0).y;
        }
    }
}
"""


def test_a_product_with_a_double_is_not_rounded_to_float(tmp_path):
    path = tmp_path / "doubles.cgl"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), backend="directx")
    helper = "__crossgl_precise_product_float"
    # The definitions follow the prototypes.
    scaled, pair = (
        code[code.rindex(name) :].split("\n}")[0]
        for name in ("double scaled(", "double2 pair(")
    )
    # Only the product of two floats keeps its helper.
    assert scaled.count(f"{helper}(") == 1
    assert f"{helper}((f * f))" in scaled
    assert helper not in pair


@pytest.mark.parametrize("left, right", [("double", "float"), ("float", "double")])
def test_the_type_of_mixed_products(left, right):
    from crosstl.translator.codegen.directx_codegen import HLSLCodeGen

    codegen = HLSLCodeGen()
    assert codegen.hlsl_mixed_floating_type(left, right) == "double"
    assert codegen.hlsl_mixed_floating_type(f"{left}3", right) == "double3"
    assert codegen.hlsl_mixed_floating_type(left, f"{right}3") == "double3"
