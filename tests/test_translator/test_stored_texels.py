"""A value stored in a four-component image is converted and repeated, as HLSL's ``image[p] = 1`` is."""

import pytest

import crosstl
from tools.coverage import validators

HLSL = """
RWTexture2D<float4> colours : register(u0);
RWTexture3D<int4> cells : register(u1);
RWBuffer<float4> values : register(u2);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    colours[id.xy] = 1;
    colours[id.yx] = id.x;
    colours[id.xz] = id.xyzx;
    colours[id.zz] = 0.5;
    cells[id] = id.y;
    cells[id.zyx] = 0;
    VALUES
}
"""
EXPECTED = {
    "opengl": [
        "imageStore(colours, ivec2(gl_GlobalInvocationID.xy), vec4(1.0));",
        "vec4(float(gl_GlobalInvocationID.x))",
        "vec4(gl_GlobalInvocationID.xyzx)",
        "vec4(0.5)",
        "ivec4(int(gl_GlobalInvocationID.y))",
        "ivec4(0)",
    ],
    "metal": ["colours.write(float4(1.0), ", "float4(id.xyzx)", "int4(int(id.y))"],
    "wgsl": ["vec4<f32>(1.0)", "vec4<f32>(f32(id.x))", "vec4<i32>(i32(id.y))"],
    "directx": ["colours[id.xy] = float4(1.0, 1.0, 1.0, 1.0);"],
    "rust": ["Vec4::new(0.5, 0.5, 0.5, 0.5)"],
    "vulkan": [],
    "slang": [],
}


@pytest.mark.parametrize("backend", EXPECTED)
def test_stored_values_become_texels(tmp_path, backend):
    path = tmp_path / "shader.hlsl"
    # Rust has no buffer image and WGSL no writable one.
    buffers = backend not in ("rust", "wgsl")
    path.write_text(HLSL.replace("VALUES", "values[id.x] = 1;" if buffers else ""))
    if not buffers:
        path.write_text(
            path.read_text().replace("RWBuffer<float4> values : register(u2);", "")
        )
    generated = crosstl.translate(str(path), backend=backend, format_output=False)
    for text in EXPECTED[backend]:
        assert text in generated
    language = {"opengl": "glsl", "vulkan": "spirv", "directx": "hlsl"}.get(
        backend, backend
    )
    if validators.available(language):
        verdict = validators.validate(language, generated, "compute")
        assert verdict.accepted, verdict.log
