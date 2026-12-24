"""GLSL ES output names a format for the images whose source leaves it to the bound view.

ESSL 3.20 section 4.4.7 requires a format on every image. HLSL typed UAVs and Slang ``RWTexture2D<T>`` name only the
texel type, so the image takes its 32-bit format, as WGSL output does.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused
from crosstl.translator.refusals import OpenGLRefusal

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

HELPERS = """
RWTexture2D<float4> images[3] : register(u0); RWTexture2D<float> single : register(u5);
void unused(RWTexture2D<float4> t, uint2 p) { t[p] += 1; }
void inner(RWTexture2D<float4> t, uint2 p) { t[p] += float4(1, 2, 3, 4); }
void outer(RWTexture2D<float4> t[3], uint i, uint2 p) { inner(t[i], p); }
void add(RWTexture2D<float> t, uint2 p) { t[p] += 1; }
[numthreads(1, 1, 1)] void main(uint3 q : SV_DispatchThreadID) {
    outer(images, q.x & 1, q.xy); inner(images[2], q.xy); add(single, q.xy);
}
"""
ATOMIC = """
shader Atomic {
    @format(rgba32ui) uimage2D a;
    compute { void main() { uint old = imageAtomicAdd(a, ivec2(0, 0), 1u); } }
}
"""

KERNEL = """
extern "C" __global__ void probe(float* o, cudaSurfaceObject_t img) {
    int i = threadIdx.x;
    float4 v = surf2Dread<float4>(img, i * 16, 0);
    surf2Dwrite(v, img, i * 16, 0);
    o[i] = v.x;
}
"""

# The host chooses the workgroup size of a CUDA kernel.
WORKGROUP_SIZE = "".join(f"#define CROSSGL_WORKGROUP_SIZE_{axis} 1\n" for axis in "XYZ")


def translate(tmp_path, source, suffix="hlsl"):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="gles", format_output=False)
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "probe.comp"
        version, _newline, rest = code.partition("\n")
        shader.write_text(f"{version}\n{WORKGROUP_SIZE}{rest}")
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


def test_an_image_both_read_and_written_is_declared_for_each(tmp_path):
    code = translate(tmp_path, READ_AND_WRITTEN)
    assert "layout(rgba32f, binding = 0) writeonly uniform image2D a;" in code
    assert "layout(rgba32f, binding = 0) readonly uniform image2D a_read;" in code
    assert "imageStore(a, ivec2(gl_GlobalInvocationID.xy), (imageLoad(a_read, " in code


def test_helpers_read_and_write_the_images_they_are_called_with(tmp_path):
    code = translate(tmp_path, HELPERS)
    assert "readonly uniform image2D images_read[3];" in code
    assert "imageStore(images[1], ivec2(p), (imageLoad(images_read[1], " in code
    # An image of a format that ES lets a shader read and write keeps one declaration.
    assert "layout(r32f, binding = 5) uniform image2D single;" in code
    assert "single_read" not in code
    # An image parameter has neither a format nor an access, so no function keeps one.
    assert "image2D t" not in code
    assert "unused" not in code


def test_atomic_operations_need_a_32_bit_channel(tmp_path):
    with pytest.raises(OpenGLRefusal, match="atomic operations only on r32f"):
        translate(tmp_path, ATOMIC, "cgl")


def test_the_image_parameters_of_a_kernel_are_resources(tmp_path):
    code = translate(tmp_path, KERNEL, "cu")
    assert "readonly uniform image2D img_read;" in code
    assert "imageLoad(img_read, " in code
    assert "imageStore(img, " in code
    assert "void main()" in code
