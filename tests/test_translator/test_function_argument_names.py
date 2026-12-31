"""An argument of a kernel named like a function of its file: the function gives way, since the host binds the argument."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

HEAD = """#include <metal_stdlib>
using namespace metal;
float weight(float2 color) { return color.x * 2.0f + color.y; }
float weight(float grey) { return grey * 10.0f; }
float twice(float2 color) { return weight(color) * 2.0f + weight(1.0f); }
"""
KERNELS = {
    "a buffer": (
        "kernel void main0(device float* weight [[buffer(0)]], constant float& scale [[buffer(1)]],"
        " uint i [[thread_position_in_grid]]) {\n"
        "  weight[i] = twice(float2(weight[i], weight[i + 1])) * scale;\n}\n"
    ),
    "a constant": (
        "kernel void main0(device float* out [[buffer(0)]], constant float& weight [[buffer(1)]],"
        " uint i [[thread_position_in_grid]]) {\n"
        "  out[i] = twice(float2(out[i], out[i + 1])) * weight;\n}\n"
    ),
    "a function that nothing calls": (
        "kernel void main0(device float* twice [[buffer(0)]], constant float& scale [[buffer(1)]],"
        " uint i [[thread_position_in_grid]]) {\n"
        "  twice[i] = ((twice[i] * 2 + twice[i + 1]) * 2 + 10) * scale;\n}\n"
    ),
}
TEXTURE = """
struct Vertex { float4 position [[position]]; float2 uv; };
fragment float4 shade(Vertex in [[stage_in]], texture2d<float> weight [[texture(0)]],
                      sampler twice [[sampler(0)]]) {
  return float4(weight.sample(twice, in.uv).x);
}
fragment float4 plain(Vertex in [[stage_in]]) { return float4(twice(in.uv)); }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("case", KERNELS)
def test_kernels(tmp_path, target, case):
    buffers = [("f", [3, 4]), ("f", [0.5])]
    values = kernel_values(tmp_path, HEAD + KERNELS[case], target, buffers, 1)
    assert values[0] == [15, 4]


@pytest.mark.parametrize(
    "target, language, compiler",
    [("directx", "hlsl", "dxc"), ("opengl", "glsl", "glslangValidator")],
)
def test_the_host_finds_its_resources(tmp_path, target, language, compiler):
    source = HEAD + TEXTURE
    if target == "opengl":
        source = source[: source.index("fragment float4 plain")]
    path = tmp_path / "shade.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "float weight_fn(" in code and "float twice_fn(" in code
    # HLSL keeps textures and samplers apart, GLSL joins them.
    names = ["weight"] if target == "opengl" else ["weight", "twice"]
    assert all(f" {name}" in code for name in names)
    if not validators.command(compiler):
        pytest.skip(f"needs {compiler}")
    entry = "PSMain" if target == "directx" else "main"
    verdict = validators.validate(language, code, "fragment", entry)
    assert verdict.accepted, verdict.log
