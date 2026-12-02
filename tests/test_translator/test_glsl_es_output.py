"""GLSL ES 3.x output (the ``gles`` target) follows the ESSL rules desktop GLSL does not have.

ESSL 3.20 section 4.1.10 has no implicit conversions, section 4.10 makes every storage image whose format is not
``r32f``, ``r32i`` or ``r32ui`` ``readonly`` or ``writeonly``, and GLSL ES has no ray tracing, mesh or task stages and
no desktop-only extensions. ``noperspective`` needs GL_NV_shader_noperspective_interpolation, which OpenGL ES has
and WebGL 2 does not.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import (
    OpenGLLoweringRefused,
    WebGLLoweringRefused,
)
from crosstl.translator.codegen.stage_refusals import StageUnsupportedError

GLSLANG = shutil.which("glslangValidator")
needs_glslang = pytest.mark.skipif(
    GLSLANG is None, reason="glslangValidator is not installed"
)

IMAGES_COMP = """#version 450
layout(local_size_x = 8) in;
layout(rgba8, binding = 0) uniform image2D dst;
layout(rgba8, binding = 1) uniform image2D src;
layout(r32f, binding = 2) uniform image2D acc;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    vec4 c = imageLoad(src, p);
    imageStore(dst, p, c * 2.0);
    imageStore(acc, p, imageLoad(acc, p) + vec4(1.0));
}
"""

READ_WRITE_RGBA8_COMP = """#version 450
layout(local_size_x = 8) in;
layout(rgba8, binding = 0) uniform image2D img;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    imageStore(img, p, imageLoad(img, p) * 2.0);
}
"""

INTEGER_LITERALS_FRAG = """#version 450
out vec4 color;
void main() {
    float s = sqrt(2);
    float k = 3;
    color = vec4(s, k, 0.0, 1.0);
}
"""

NOPERSPECTIVE_FRAG = """#version 450
noperspective in vec2 uv;
out vec4 color;
void main() { color = vec4(uv, 0.0, 1.0); }
"""

RAY_GENERATION = """#version 460
#extension GL_EXT_ray_tracing : require
layout(binding = 0, rgba8) uniform image2D img;
void main() { imageStore(img, ivec2(gl_LaunchIDEXT.xy), vec4(1.0)); }
"""

STENCIL_EXPORT_FRAG = """#version 450
#extension GL_ARB_shader_stencil_export : require
out vec4 color;
void main() { gl_FragStencilRefARB = 1; color = vec4(1.0); }
"""

SAMPLE_COVERAGE_HLSL = """
float4 PSMain(float4 pos : SV_Position, uint mask : SV_Coverage) : SV_Target {
    return float4(mask & 1u, 0, 0, 1);
}
"""

HALF_CGL = """shader HalfSquare {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            half v = half(fin[i]);
            outp[i] = float(v * v);
        }
    }
}
"""

PARTITIONED_CGL = """shader Partitioned {
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer vec3* sums;
        buffer uvec4* masks;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            vec3 a = vec3(fin[i], fin[i + 1u], fin[i + 2u]);
            uvec4 m = subgroupPartitionNV(a);
            masks[i] = m;
            sums[i] = subgroupPartitionedExclusiveAddNV(a, m);
        }
    }
}
"""


BUILTIN_NAMED_GLOBAL_CU = """__constant__ float mod[3] = {0.5f, 1.0f, 4.0f};
extern "C" __global__ void probe(const int* iin, float* outp) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = iin[i] & 1;
    outp[i] = mod[k] * 32.0f + mod[2 - k];
}
"""

SIGNED_LANE_HLSL = """RWStructuredBuffer<float> values : register(u0);
[numthreads(32, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int lane = int(id.x) ^ 1;
    values[id.x] = WaveReadLaneAt(values[id.x], lane);
}
"""

BUFFER_DIMENSIONS_HLSL = """RWStructuredBuffer<float> values : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint count;
    uint stride;
    values.GetDimensions(count, stride);
    values[0] = float(count);
}
"""

POPULATION_COUNT_HIP = """#include <hip/hip_runtime.h>
__global__ void count_bits(unsigned int* values) {
    unsigned int bits = __popc(values[threadIdx.x]);
    values[threadIdx.x] = bits;
}
"""


def _translate(tmp_path, name, text, backend):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _glslang(tmp_path, name, text):
    path = tmp_path / f"out-{name}"
    path.write_text(text, encoding="utf-8")
    result = subprocess.run(
        [GLSLANG, str(path)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_gles_storage_images_take_their_access_from_their_use(tmp_path):
    translated = _translate(tmp_path, "images.comp", IMAGES_COMP, "gles")

    assert translated.startswith("#version 310 es\n")
    assert "layout(rgba8, binding = 0) writeonly uniform image2D dst;" in translated
    assert "layout(rgba8, binding = 1) readonly uniform image2D src;" in translated
    # r32f images may be read and written (ESSL 3.20 section 4.10).
    assert "layout(r32f, binding = 2) uniform image2D acc;" in translated
    if GLSLANG:
        _glslang(tmp_path, "images.comp", translated)


def test_gles_refuses_a_read_write_image_of_another_format(tmp_path):
    with pytest.raises(OpenGLLoweringRefused, match="both reads and writes it"):
        _translate(tmp_path, "rw.comp", READ_WRITE_RGBA8_COMP, "gles")


def test_desktop_output_keeps_a_read_write_image_of_any_format(tmp_path):
    translated = _translate(tmp_path, "rw.comp", READ_WRITE_RGBA8_COMP, "opengl")

    assert "readonly" not in translated and "writeonly" not in translated
    if GLSLANG:
        _glslang(tmp_path, "rw.comp", translated)


def test_gles_writes_integer_literals_in_the_float_type_they_need(tmp_path):
    translated = _translate(tmp_path, "lit.frag", INTEGER_LITERALS_FRAG, "gles")

    assert translated.startswith("#version 300 es\n")
    assert "sqrt(2.0)" in translated
    assert "float k = 3.0;" in translated
    if GLSLANG:
        _glslang(tmp_path, "lit.frag", translated)


def test_gles_enables_the_noperspective_extension(tmp_path):
    translated = _translate(tmp_path, "np.frag", NOPERSPECTIVE_FRAG, "gles")

    lines = translated.splitlines()
    assert lines[:2] == [
        "#version 300 es",
        "#extension GL_NV_shader_noperspective_interpolation : require",
    ]
    assert "noperspective in vec2 uv;" in translated
    if GLSLANG:
        _glslang(tmp_path, "np.frag", translated)


def test_webgl_refuses_noperspective(tmp_path):
    with pytest.raises(
        WebGLLoweringRefused, match="GL_NV_shader_noperspective_interpolation"
    ):
        _translate(tmp_path, "np.frag", NOPERSPECTIVE_FRAG, "webgl")


def test_gles_refuses_ray_tracing_stages(tmp_path):
    with pytest.raises(StageUnsupportedError, match="ray_generation"):
        _translate(tmp_path, "ray.rgen", RAY_GENERATION, "gles")


def test_desktop_output_keeps_ray_tracing_stages(tmp_path):
    translated = _translate(tmp_path, "ray.rgen", RAY_GENERATION, "opengl")

    assert "#extension GL_EXT_ray_tracing : require" in translated


def test_gles_refuses_the_desktop_stencil_export(tmp_path):
    with pytest.raises(OpenGLLoweringRefused, match="GL_ARB_shader_stencil_export"):
        _translate(tmp_path, "stencil.frag", STENCIL_EXPORT_FRAG, "gles")


@needs_glslang
def test_an_hlsl_coverage_input_reads_the_int_sample_mask_as_uint(tmp_path):
    translated = _translate(tmp_path, "coverage.hlsl", SAMPLE_COVERAGE_HLSL, "opengl")

    assert "uint mask = uint(gl_SampleMaskIn[0]);" in translated
    _glslang(tmp_path, "coverage.frag", translated)


def test_gles_rounds_half_values_from_glsl_es_3_10(tmp_path):
    # The rounding helper needs findMSB, which GLSL ES has from 3.10.
    translated = _translate(tmp_path, "half.cgl", HALF_CGL, "gles")

    assert translated.startswith("#version 310 es\n")
    assert "float crossgl_round_half1(float value)" in translated
    if GLSLANG:
        _glslang(tmp_path, "half.comp", translated)


def test_gles_subgroup_helpers_declare_no_double_overloads(tmp_path):
    translated = _translate(tmp_path, "partitioned.cgl", PARTITIONED_CGL, "gles")

    assert "uvec4 crossglWaveMatch(vec3 value)" in translated
    assert "double" not in translated and "dvec" not in translated
    if GLSLANG:
        _glslang(tmp_path, "partitioned.comp", translated)


def test_desktop_subgroup_helpers_keep_their_double_overloads(tmp_path):
    translated = _translate(tmp_path, "partitioned.cgl", PARTITIONED_CGL, "opengl")

    assert "uvec4 crossglWaveMatch(dvec3 value)" in translated
    if GLSLANG:
        _glslang(tmp_path, "partitioned.comp", translated)


def test_gles_renames_a_global_named_like_a_builtin_function(tmp_path):
    # A global ``mod`` hides the built-in and GLSL ES then refuses the name where it is read.
    translated = _translate(tmp_path, "reserved.cu", BUILTIN_NAMED_GLOBAL_CU, "gles")

    assert "float mod_[3]" in translated and "mod[" not in translated
    if GLSLANG:
        _glslang(tmp_path, "reserved.comp", translated)


def test_gles_writes_a_signed_subgroup_lane_as_uint(tmp_path):
    # GL_KHR_shader_subgroup declares the lane id uint, and GLSL ES does not convert an int argument to it.
    translated = _translate(tmp_path, "lane.hlsl", SIGNED_LANE_HLSL, "gles")

    assert "subgroupShuffle(values[gl_GlobalInvocationID.x], uint(lane))" in translated
    if GLSLANG:
        _glslang(tmp_path, "lane.comp", translated)


def test_gles_converts_a_buffer_length_stored_to_a_uint_count(tmp_path):
    translated = _translate(tmp_path, "dims.hlsl", BUFFER_DIMENSIONS_HLSL, "gles")

    assert "count = uint(values.length());" in translated
    if GLSLANG:
        _glslang(tmp_path, "dims.comp", translated)


def test_gles_converts_the_int_bit_count_of_a_uint(tmp_path):
    translated = _translate(tmp_path, "popc.hip", POPULATION_COUNT_HIP, "gles")

    assert "uint bits = uint(bitCount(values[gl_LocalInvocationID.x]));" in translated
