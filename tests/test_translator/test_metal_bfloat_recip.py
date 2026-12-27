import crosstl

SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <typename T> struct recip;
template <> struct recip<float> {
    float operator()(float x) { return 1.0f / x; }
};
template <> struct recip<bfloat> {
    bfloat operator()(bfloat x) { return bfloat(1.0f / float(x)); }
};
template <typename T> T sigmoid(T x) {
    return T(recip<T>()(1 + exp(-x)));
}
kernel void k(device bfloat *out [[buffer(0)]],
              uint i [[thread_position_in_grid]]) {
    out[i] = sigmoid<bfloat>(bfloat(i));
}
"""


def test_bfloat_sigmoid_recip_uses_float_overload(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "recip_bfloat16(1 + exp" not in code
    assert "recip_float(1 + exp" in code
