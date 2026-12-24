"""Array sizes, deduced sizes and default arguments of HLSL function templates."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
RWStructuredBuffer<float> values : register(u0);

template<typename T, int N> T total(T a[N])
{
    T sum = (T)0;
    for (int k = 0; k < N; k++) sum += a[k];
    return sum;
}

template<int R, int C> float grid(float a[R][C]) { return a[R - 1][C - 1]; }

template<uint N> void scale(inout float a[N], float by)
{
    for (uint k = 0; k < N; k++) a[k] *= by;
}

template<typename T> T limit(T v, T low = (T)0, T high = (T)1)
{
    return max(low, min(v, high));
}

namespace shapes { float area(float w, float h = 2) { return w * h; } }

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float x = values[id.x];
    float a[3] = {x, 2, 3};
    int b[2] = {4, 5};
    float g[2][3] = {{x, 1, 2}, {3, 4, 5}};
    float r = BODY;
    values[id.x] = r;
}
"""

BODIES = [
    "total<float, 3>(a) + total<int, 2>(b)",
    "total(a) + total(b)",
    "grid<2, 3>(g)",
    "limit<float>(x) + limit(x) + limit(x, 2.0f) + limit(x, 2.0f, 3.0f)",
    "shapes::area(x) + shapes::area(x, 3)",
    "0; scale<3>(a, 2); r = a[1]",
]


def _translate(tmp_path, body, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(SOURCE.replace("BODY", body))
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("body", BODIES)
@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_output_compiles(tmp_path, body, backend):
    text = _translate(tmp_path, body, backend)
    tool, suffix, options = {
        "directx": ("dxc", "hlsl", ["-T", "cs_6_6", "-E", "CSMain"]),
        "opengl": ("glslangValidator", "comp", ["-S", "comp"]),
        "vulkan": ("spirv-as", "spvasm", ["-o", str(tmp_path / "out.spv")]),
    }[backend]
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    output = tmp_path / f"out.{suffix}"
    output.write_text(text)
    result = subprocess.run(
        [tool, *options, str(output)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr + text


@pytest.mark.parametrize("body", BODIES[:2])
def test_array_parameters_have_their_size(tmp_path, body):
    text = _translate(tmp_path, body, "directx")
    assert "total_float_3(in float a[3])" in text
    assert "total_int_2(in int a[2])" in text
    assert "[N]" not in text


def test_an_omitted_template_argument_calls_an_overload(tmp_path):
    text = _translate(tmp_path, "limit(x)", "cgl")
    assert "generic<T> T limit(T v) {" in text
    assert "return limit(v, T(0), T(1));" in text
    assert "limit(x)" in text


def test_a_vector_size_that_a_template_binds_is_refused(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text("""
        RWStructuredBuffer<float> values : register(u0);
        template<typename T, int N> T first(vector<T, N> v) { return v[0]; }
        [numthreads(1, 1, 1)]
        void main() { values[0] = first<float, 2>(float2(1, 2)); }
        """)
    with pytest.raises(Exception, match="size that depends on a template parameter"):
        crosstl.translate(str(path), backend="directx", format_output=False)
