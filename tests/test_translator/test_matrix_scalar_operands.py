"""An integer scalar combined with a matrix becomes a ``float`` where the target converts nothing."""

import pytest

import crosstl
from tools.coverage import validators

HLSL = """
cbuffer Block : register(b0) { float4x4 world; int count; };
float2x2 twice(float2x2 m) { return m * 2; }
float4 main(float3 n : N, nointerpolation int i : I) : SV_Target {
    float2x2 b = float2x2(n.xy, n.xy);
    b = b + 1;
    b += 2;
    b = 1 - b;
    b *= i;
    b = -b / count;
    float2x2 c = i * twice(b) * 3;
    return c[0].xyxy + (world * 2)[0] + mul(world, 1.0.xxxx) * 2;
}
"""


@pytest.mark.parametrize(
    ("backend", "language"),
    [("opengl", "glsl"), ("gles", "gles"), ("webgl", "webgl"), ("vulkan", "spirv")]
    + [("wgsl", "wgsl"), ("rust", "rust")],
)
def test_matrices_take_integer_scalars(tmp_path, backend, language):
    path = tmp_path / "shader.hlsl"
    path.write_text(HLSL)
    generated = crosstl.translate(str(path), backend=backend, format_output=False)
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log
    expected = {
        "gles": ["b += 2.0;", "b *= float(i);", "(1.0 - b)", "(float(i) * twice(b))"],
        "wgsl": ["b *= f32(i);", "(f32(i) * twice(b))"],
        "rust": ["b *= (i as f32);"],
    }
    for text in expected.get(backend, []):
        assert text in generated
