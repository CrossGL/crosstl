"""MSL calls on narrow integer values keep their widths even in wider local registers."""

from pathlib import Path

from crosstl import translate
from tests.test_translator.test_metal_builtin_ownership import _compile


def test_narrow_locations_select_fixed_width_operations(tmp_path):
    fixture = (
        Path(__file__).parents[1]
        / "conformance/cases/m_fixed_width_functions/src.metal"
    )
    code = translate(str(fixture), backend="metal", format_output=False)
    for scalar in ("char", "uchar", "short", "ushort"):
        for operation in ("absdiff", "addsat", "hadd", "mulhi", "rhadd", "subsat"):
            assert f"metal::{operation}({scalar}(x), {scalar}(y))" in code
        for operation in ("madhi", "madsat"):
            assert f"metal::{operation}({scalar}(x), {scalar}(y), {scalar}(z))" in code
    assert "int2(metal::subsat(short2(" in code
    assert "uint(metal::absdiff(short(x), short(y)))" in code
    # Only the two original 32-bit calls use a plain word rotation.
    assert code.count("rotate(x, y)") == 2
    assert code.count("0x01010101u") == 2
    assert code.count("0x00010001u") == 2
    _compile(code, "metal", tmp_path)


def test_nested_fixed_width_calls_and_side_effects(tmp_path):
    path = tmp_path / "nested.metal"
    path.write_text("""
#include <metal_stdlib>
using namespace metal;
kernel void k(device char2* a [[buffer(0)]], device uint2* o [[buffer(1)]]) {
    int i = 0;
    char2 x = a[0];
    char2 y = a[1];
    o[0] = uint2(rotate(absdiff(x, y), uchar2(1)));
    o[1] = uint2(addsat(mulhi(x, y), a[i++]));
    o[2] = uint2(rotate(x, a[i++]));
    o[3] = uint2(i);
}
""")
    code = translate(str(path), backend="metal", format_output=False)
    assert code.count("i++") == 2
    assert "metal::addsat(char2(int2(metal::mulhi(char2(x), char2(y)))" in code
    assert "uint2(uchar2(metal::rotate(" in code
    assert "int2(char2(metal::rotate(" in code
    _compile(code, "metal", tmp_path)


def test_user_function_named_rotate_keeps_its_own_body(tmp_path):
    path = tmp_path / "custom.cgl"
    path.write_text("""
shader Custom {
    int rotate(int16_t x, int16_t y) { return 123 + x - y; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        RWStructuredBuffer<int> outp @binding(0);
        void main() {
            int16_t x = int16_t(outp[1]);
            outp[0] = rotate(x, x);
        }
    }
}
""")
    code = translate(str(path), backend="metal", format_output=False)
    assert "123" in code
    assert "metal::rotate" not in code
    _compile(code, "metal", tmp_path)
