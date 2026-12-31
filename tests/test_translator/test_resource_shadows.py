"""A local or parameter may hide a global texture, sampler or image of the same name."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

HLSL = """
Texture2D t : register(t0);
SamplerState s : register(s0);
StructuredBuffer<float4> values : register(t1);
struct Pair { float t; float s; };
float twice(float t) { return t * 2; }
Pair pair(float t, float s) { Pair p; p.t = t; p.s = s; return p; }
float4 look(float2 p) { return t.Sample(s, p); }
float4 main(float2 uv : TEXCOORD) : SV_Target {
    float4 c = t.Sample(s, uv) * twice(uv.x);
    {
        float t = uv.x;
        t += 1;
        c *= t;
    }
    for (int s = 0; s < 3; s++) c += s;
    Pair p = pair(1, 2);
    c += p.t * t.Sample(s, uv) * p.s + values[0];
    float values = c.x;
    float t = values;
    return look(uv) * t + c;
}
"""
LANGUAGES = {
    "opengl": "glsl",
    "gles": "gles",
    "vulkan": "spirv",
    "slang": "slang",
    "wgsl": "wgsl",
    "metal": "metal",
    "directx": "hlsl",
}


def translate(tmp_path, name, source, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", LANGUAGES)
def test_hidden_resources_keep_their_uses(tmp_path, backend):
    generated = translate(tmp_path, "shader.hlsl", HLSL, backend)
    if backend == "opengl":
        assert "float twice(float t_1)" in generated
        assert re.search(r"float (t_\d+) = uv\.x;\s+\1 = \(\1 \+ 1\)", generated)
        assert len(re.findall(r"texture\(t, ", generated)) == 3
    language = LANGUAGES[backend]
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


def test_programs_without_hidden_resources_keep_their_names(tmp_path):
    source = HLSL.replace("Texture2D t ", "Texture2D image ")
    source = source.replace("t.Sample(s, ", "image.Sample(linear_sampler, ")
    source = source.replace("SamplerState s ", "SamplerState linear_sampler ")
    source = source.replace("float values = c.x;", "").replace("t = values", "t = c.x")
    generated = translate(tmp_path, "shader.hlsl", source, "opengl")
    assert "float twice(float t)" in generated
    assert not re.search(r"\b[ts]_\d\b", generated)


def test_crossgl_output_keeps_the_names(tmp_path):
    assert "_1" not in translate(tmp_path, "shader.hlsl", HLSL, "cgl")


ADDED = """
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
StructuredBuffer<float4> b : register(t1);
float4 main(float2 uv : TEXCOORD0, nointerpolation int k : TEXCOORD1) : SV_Target {
    uint64_t wide = (uint64_t)k * 3ULL;
    return t.Gather(s, uv) + b[k] + (float)(wide >> 3);
}
"""


def test_functions_that_the_translation_adds_hide_no_resource(tmp_path):
    """The multiplication of 64-bit integers that WebGL gets has a parameter ``b``."""
    generated = translate(tmp_path, "shader.hlsl", ADDED, "webgl")
    assert re.search(r"uvec2 cgl_wide_mul\(uvec2 \w+, uvec2 b_1\)", generated)
    if validators.available("webgl"):
        verdict = validators.validate("webgl", generated, "fragment")
        assert verdict.accepted, verdict.log


KERNELS = """
#include <metal_stdlib>
using namespace metal;
static int pick(int k, device const uchar* q) { return q[k] + k; }
struct Block { uchar d[12]; float s; };
kernel void first(device const void* a [[buffer(0)]], device int* dst [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    device const Block* b = (device const Block*)a + i;
    dst[i] = pick(1, b->d);
}
kernel void second(device const void* c [[buffer(0)]], device int* dst [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    device const Block* b = (device const Block*)c + i;
    dst[i] = pick(2, b->d);
}
kernel void third(device const char* q [[buffer(0)]], device const char* k [[buffer(1)]],
                  device float* dst [[buffer(2)]], constant uint& n [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    dst[i] = ((device const float*)(k + i * n))[i] + ((device const float*)q)[i];
}
"""


@pytest.mark.parametrize("backend", ["directx", "slang", "vulkan"])
def test_every_copy_of_a_helper_reads_its_own_parameter(tmp_path, backend):
    """``pick`` is written once per buffer, and its ``k`` hides the buffer ``k`` of the third kernel."""
    generated = translate(tmp_path, "kernels.metal", KERNELS, backend)
    if backend != "vulkan":
        copies = re.findall(
            r"^\w+ pick_\w+\(int (\w+), int \w+\)\s*\{(.*?)^\}", generated, re.M | re.S
        )
        assert len(copies) == 2
        for parameter, body in copies:
            assert parameter != "k"
            assert not re.search(r"\bk\b", body)
            assert len(re.findall(rf"\b{parameter}\b", body)) == 2
    language = LANGUAGES[backend]
    if validators.available(language):
        verdict = validators.validate(language, generated, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_kernels_translated_together_keep_their_own_buffers(tmp_path, backend):
    path = tmp_path / "kernels.metal"
    path.write_text(KERNELS)
    entries = ["first", "second", "third"]
    shaders = crosstl.translate_entries(
        str(path), backend, entries, format_output=False
    )
    for name in entries:
        buffers = re.findall(r"readonly buffer (\w+)", shaders[name])
        assert ("kBuffer" in buffers) == (name == "third")
        if validators.available(LANGUAGES[backend]):
            verdict = validators.validate(LANGUAGES[backend], shaders[name], "compute")
            assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_local_hides_a_parameter_of_the_caller(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
void add(thread float& v, float k) { float t = v + k; v = t; }
void outer(thread float& v, thread float& w) {
  add(v, 1.0f);
  { float v = w + 3.0f; add(v, 1.0f); w += v; }
  for (int v = 0; v < 3; v++) w += float(v);
  { float w = v; if (w > 2.0f) v += w; }
  v *= 2;
}
[[kernel, max_total_threads_per_threadgroup(1)]]
void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v = o[i], w = 1;
  outer(v, w);
  { float v = 2; o[i] += v; }
  o[i] += v + 100 * w;
}
"""
    options = {"source_options": {"threadgroup_size": (1, 1, 1)}}
    (out,) = kernel_values(tmp_path, source, target, [("f", [1, 3])], 2, **options)
    assert out == [907, 921]


BLOCKS = """
shader S {
    compute {
        layout(local_size_x = 1) in;
        RWStructuredBuffer<float> o;
        void main() {
            float v = o[0];
            float w = o[1];
            for (int v = 0; v < 3; v++) { w += float(v); }
            v += w;
            if (v > 1.0) { int v = 2; w += float(v); } else { v = w * 0.5; }
            while (w < 20.0) { int v = 7; w += float(v); }
            v += w;
            do { int v = 1; w += float(v); } while (w < 25.0);
            switch (int(o[2])) { case 1: { int v = 3; w += float(v); break; } default: v += w; break; }
            v += w;
            o[0] = v;
            o[1] = w;
        }
    }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_variable_keeps_its_type_after_a_block_that_hides_it(tmp_path, target):
    buffers = [("f", [2.0, 1.0, 1.0])]
    results = kernel_values(tmp_path, BLOCKS, target, buffers, 1, suffix=".cgl")
    assert list(results[0])[:2] == [54.0, 28.0]


HIDDEN_CONSTANTS = """
constant int SIZE = 5;
constant float SCALE = 0.5f;
constant float TABLE[3] = {1.0f, 2.0f, 4.0f};
float scaled(float v, int SIZE) { return v * SCALE + float(SIZE); }
float sum(thread float* TABLE) { return TABLE[0] + TABLE[1]; }
kernel void k(device float* o [[buffer(0)]]) {
  float all = scaled(o[0], 3) + float(SIZE);
  { int SIZE = int(o[1]); all += float(SIZE) * TABLE[2]; }
  for (int SIZE = 0; SIZE < 4; SIZE++) { float SCALE = 2.0f; all += float(SIZE) * SCALE; }
  float TABLE[2] = {o[0], o[1]};
  all += sum(TABLE) + float(SIZE) * SCALE;
  o[2] = all;
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_a_local_hides_a_constant(tmp_path, target):
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + HIDDEN_CONSTANTS
    ((*_, total),) = kernel_values(tmp_path, source, target, [("f", [4, 7, 0])], 1)
    assert total == 2 + 3 + 5 + 28 + 12 + 11 + 2.5


def test_opengl_output_keeps_a_loop_whose_counter_hides_a_constant(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
constant int SIZE = 5;
kernel void k(device float* o [[buffer(0)]]) {
  for (int SIZE = 0; SIZE < 4; SIZE++) o[0] += float(SIZE);
  o[1] = SIZE;
}
"""
    code = translate(tmp_path, "kernel.metal", source, "opengl")
    assert re.search(r"for \(int (SIZE\w+) = 0; \(?\1 < 4\)?;", code)
    assert re.search(r"\bSIZE;|\(SIZE\);", code)


def test_opengl_output_keeps_a_loop_whose_counter_hides_an_opencl_constant(tmp_path):
    source = """
__constant int SIZE = 5;
__kernel void k(__global float* o) {
  for (int SIZE = 0; SIZE < 4; SIZE++) o[0] += (float)SIZE;
  o[1] = (float)SIZE;
}
"""
    values = [("f", [0, 0])]
    (found,) = kernel_values(tmp_path, source, "opengl", values, 1, suffix=".cl")
    assert found == [6, 5]


HELPERS = {
    ".comp": (
        """#version 450
layout(local_size_x = 1) in;
const int LAST = 2;
const float GRID[3] = float[3](0.5, 2.0, 4.0);
layout(std430, binding = 0) buffer Values { float o[]; };
float shifted(float v) { return v + GRID[1] + float(LAST); }
void main() {
  int LAST = 5;
  o[0] = shifted(float(LAST));
  { int GRID = 7; o[1] = float(GRID); }
  o[2] = GRID[2];
}
"""
    ),
    ".cgl": (
        """shader Names {
  const int LAST = 2;
  const float GRID[3] = {0.5, 2.0, 4.0};
  RWStructuredBuffer<float> o;
  compute {
    layout(local_size_x = 1) in;
    float shifted(float v) { return v + GRID[1] + float(LAST); }
    void main(uint3 GRID @gl_WorkGroupID) {
      int LAST = 5 + int(GRID.x);
      o[0] = shifted(float(LAST));
      { int GRID = 7; o[1] = float(GRID); }
      o[2] = float(GRID.y) + 4.0;
    }
  }
}
"""
    ),
}


@pytest.mark.parametrize("suffix", HELPERS)
@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_a_helper_reads_the_constant_that_its_caller_hides(tmp_path, target, suffix):
    """HLSL output passed the caller's variable to the helper, which computed with it."""
    values = [("f", [0, 0, 0])]
    (found,) = kernel_values(
        tmp_path, HELPERS[suffix], target, values, 1, suffix=suffix
    )
    assert found == [9, 7, 4]


CUDA_BLOCKS = """
__constant__ const float SCALE = 1.5f;
__device__ int most(int x, int a) { return x < a ? a : x; }
__device__ float most(float x, float a) { return x < a ? a : x; }
__global__ void k(float* o) {
  for (int i = 0; i < 1; i++) { float SCALE[2]; SCALE[0] = 2.5f; o[0] = SCALE[0]; }
  o[1] = most(SCALE, 1.0f) + int(SCALE);
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_an_array_of_a_block_is_not_the_constant_behind_it(tmp_path, target):
    """The constant was taken for the array: ``int(SCALE)`` for an address, the call for one of no overload."""
    options = {"suffix": ".cu", "source_options": {"threadgroup_size": [1, 1, 1]}}
    values = [("f", [0, 0])]
    (found,) = kernel_values(tmp_path, CUDA_BLOCKS, target, values, 1, **options)
    assert found == [2.5, 2.5]


CONSTANT_REFERENCE = """#include <metal_stdlib>
using namespace metal;
kernel void main0(device float* out [[buffer(0)]], constant uint& scale [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  { float scale = out[i]; scale += 0.5f; out[i + 1] = scale; }
  for (float scale = 0.5f; scale < 2; scale += 1) { out[i] += scale; }
  out[i + 2] = scale;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_local_hides_a_constant_of_another_type(tmp_path, target):
    """Slang output converted every ``scale`` of the kernel to the type of its constant."""
    buffers = [("f", [1.25, 0, 0]), ("I", [7])]
    values = kernel_values(tmp_path, CONSTANT_REFERENCE, target, buffers, 1)
    assert values[0] == [3.25, 1.75, 7]
