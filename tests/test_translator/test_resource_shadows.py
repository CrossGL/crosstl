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
