import crosstl


SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <typename T> T recip(T x) {
    return T(1.0f / float(x));
}
template <typename T> T sigmoid(T x) {
    return T(recip(1 + exp(-x)));
}
kernel void k(device bfloat *out [[buffer(0)]],
              uint i [[thread_position_in_grid]]) {
    out[i] = sigmoid<bfloat>(bfloat(i));
}
"""


def test_bfloat_sigmoid_recip_deduces_float_overload(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "recip_bfloat16(1 + exp" not in code
    assert "recip_float(1 + exp" in code
