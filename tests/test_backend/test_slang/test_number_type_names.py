"""Slang's vectors of one component, and the integer matrices that CrossGL lacks."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("directx", "vulkan", "opengl", "wgsl", "slang")

ONE_COMPONENT = """
RWStructuredBuffer<float> o;
struct Light { float1 range; vector<int, 1> kinds[2]; };
float1 halfOf(float1 v) { v[0] *= 0.5; return v; }
vector<T, N> twice<T : __BuiltinFloatingPointType, let N : int>(vector<T, N> v) {
    vector<T, N> r;
    for (int i = 0; i < N; i++)
        r[i] = v[i] + v[i];
    return r;
}
[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    Light light;
    light.range[0] = 3.0;
    light.kinds[0][0] = 5;
    light.kinds[1][0] = 7;
    o[0] = halfOf(light.range)[0];
    o[1] = light.kinds[1][0] - light.kinds[0][0];
    o[2] = twice(vector<float, 1>(4.0))[0];
    o[3] = twice(float3(1.0, 2.0, 3.0))[2];
    float16_t3 small = (float16_t3)o[1];
    o[4] = small.z;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_the_component_of_a_one_component_vector(tmp_path, target):
    buffers = [("f", [0.0] * 5)]
    values = kernel_values(tmp_path, ONE_COMPONENT, target, buffers, 1, suffix=".slang")
    assert values == [[1.5, 2.0, 8.0, 6.0, 2.0]]


@pytest.mark.parametrize("name", ["int16_t2x2", "matrix<uint64_t, 3, 2>"])
@pytest.mark.parametrize("target", TARGETS)
def test_integer_matrices_of_other_widths_are_refused(tmp_path, name, target):
    source = tmp_path / "shader.slang"
    source.write_text(
        'RWStructuredBuffer<uint> o;\n[shader("compute")] [numthreads(1, 1, 1)]\n'
        f"void main() {{ {name} m = ({name})1; o[0] = (uint)m[1][1]; }}\n"
    )
    with pytest.raises(ValueError, match="integer matrices hold 32-bit numbers only"):
        crosstl.translate(str(source), backend=target, format_output=False)
