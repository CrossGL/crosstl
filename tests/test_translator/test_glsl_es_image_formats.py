"""GLSL ES output names a format for the images whose source leaves it to the bound view.

ESSL 3.20 section 4.4.7 requires a format on every image. HLSL typed UAVs and Slang ``RWTexture2D<T>`` name only the
texel type, so the image takes its 32-bit format, as WGSL output does.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused

WRITES = """
RWTexture2D<float4> a : register(u0); RWTexture2D<float> b : register(u1);
RWTexture2D<uint2> c : register(u2); RWTexture3D<int4> d : register(u3);
[numthreads(1, 1, 1)] void main(uint3 q : SV_DispatchThreadID) {
    a[q.xy] = 0.5; b[q.xy] += 2.0; c[q.xy] = q.xy; d[q] = int4(q.xyzx);
}
"""
READS = """
RWTexture2D<float4> a : register(u0); RWTexture2D<float2> b : register(u1);
RWStructuredBuffer<float4> o : register(u2);
[numthreads(1, 1, 1)] void main(uint3 q : SV_DispatchThreadID) { o[q.x] = a[q.xy] + b[q.xy].xyxy; }
"""
NORMALIZED = """
RWTexture2D<unorm float4> a : register(u0);
[numthreads(1, 1, 1)] void main(uint3 q : SV_DispatchThreadID) { a[q.xy] = 0.5; }
"""
READ_AND_WRITTEN = """
RWTexture2D<float4> a : register(u0);
[numthreads(1, 1, 1)] void main(uint3 q : SV_DispatchThreadID) { a[q.xy] = a[q.xy] * 0.5; }
"""


def translate(tmp_path, source, suffix="hlsl"):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="gles", format_output=False)
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "probe.comp"
        shader.write_text(code)
        result = subprocess.run(
            [validator, str(shader)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stdout + code
    return code


@pytest.mark.parametrize("suffix", ["hlsl", "slang"])
def test_written_images_take_the_32_bit_format_of_their_texels(tmp_path, suffix):
    source = WRITES
    if suffix == "slang":
        source = source.replace("[numthreads", '[shader("compute")] [numthreads')
        # The Slang reader names rg32ui for uint2, which ESSL lacks.
        source = source.replace("<uint2>", "<uint4>").replace("= q.xy;", "= q.xyxy;")
    code = translate(tmp_path, source, suffix)
    assert "layout(rgba32f, binding = 0) writeonly uniform" in code
    assert "layout(r32f, binding = 1) uniform" in code
    assert "layout(rgba32ui, binding = 2) writeonly uniform" in code
    assert "layout(rgba32i, binding = 3) writeonly uniform" in code


def test_read_images_need_no_formatted_load_extension(tmp_path):
    code = translate(tmp_path, READS)
    assert "layout(rgba32f, binding = 0) readonly uniform" in code
    # ESSL has no two-channel format.
    assert "layout(rgba32f, binding = 1) readonly uniform" in code
    assert "GL_EXT_shader_image_load_formatted" not in code


def test_normalized_texels_are_refused(tmp_path):
    with pytest.raises(OpenGLLoweringRefused, match="leaves the format to the bound"):
        translate(tmp_path, NORMALIZED)


def test_formats_essl_lacks_are_refused(tmp_path):
    source = WRITES.replace(
        "RWTexture2D<uint2>", '[format("rg32ui")] RWTexture2D<uint2>'
    )
    source = source.replace("[numthreads", '[shader("compute")] [numthreads')
    with pytest.raises(OpenGLLoweringRefused, match="no image format rg32ui"):
        translate(tmp_path, source, "slang")


def test_an_image_both_read_and_written_keeps_its_refusal(tmp_path):
    with pytest.raises(Exception, match="read-write access only to r32f"):
        translate(tmp_path, READ_AND_WRITTEN)
