"""Textures and samplers that a program keeps in variables and chooses at run time."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

VALIDATORS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
TARGETS = ["directx", "vulkan", "opengl", "wgsl", "slang"]

PARAMETERS = """
#include <metal_stdlib>
using namespace metal;
float4 texel(texture2d<float> t, uint2 p) { return t.read(p); }
float4 element(array<texture2d<float>, 2> list, uint2 p, uint k) { return list[k].read(p) + list[0].read(p); }
texture2d<float> pick(texture2d<float> x, texture2d<float> y, uint k) { if (k > 1) return x; return y; }
kernel void k(texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]],
              array<texture2d<float>, 3> many [[texture(2)]], sampler near [[sampler(0)]], sampler far [[sampler(1)]],
              device float2* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  uint2 p = uint2(i & 1, i >> 1 & 1);
  uint n = i * PAIRS;
"""
# Each writes the value read through a variable or a conditional, and the value of the texture that it has to name.
READS = {
    "conditional": (
        """
  put((i > 1 ? a : b).read(p).x, i > 1 ? a.read(p).x : b.read(p).x);
  put(texel(i > 2 ? many[1] : a, p).y, i > 2 ? many[1].read(p).y : a.read(p).y);
"""
    ),
    "variable": (
        """
  texture2d<float> first = i > 1 ? a : b;
  const texture2d<float> same = a;
  auto deduced = i > 2 ? first : same;
  put(first.read(p).x, i > 1 ? a.read(p).x : b.read(p).x);
  put(same.read(p).y, a.read(p).y);
  put(deduced.read(p).x, a.read(p).x);
"""
    ),
    "assigned": (
        """
  texture2d<float> t;
  if (i > 1) { t = a; } else { t = many[i]; }
  put(t.read(p).x, i > 1 ? a.read(p).x : many[i].read(p).x);
  uint k = i & 1;
  t = many[k + 1];
  k = 0;
  put(t.read(p).x, many[(i & 1) + 1].read(p).x);
  { texture2d<float> t = b; put(t.read(p).z, b.read(p).z); }
"""
    ),
    "swapped": (
        """
  texture2d<float> source = a, other = b;
  for (uint step = 0; step < i; step++) { texture2d<float> held = source; source = other; other = held; }
  put(source.read(p).x, i & 1 ? b.read(p).x : a.read(p).x);
  put(texel(other, p).x, i & 1 ? a.read(p).x : b.read(p).x);
"""
    ),
    "arrays": (
        """
  array<texture2d<float>, 2> pair = {a, b};
  put(pair[i & 1].read(p).x, i & 1 ? b.read(p).x : a.read(p).x);
  texture2d<float> three[3] = {many[2], a, many[0]};
  float all = 0;
  for (auto t : three) { all = all * 2 + t.read(p).x; }
  put(all, (many[2].read(p).x * 2 + a.read(p).x) * 2 + many[0].read(p).x);
  pair[0] = three[i % 3];
  put(pair[0].read(p).x, i % 3 == 0 ? many[2].read(p).x : i % 3 == 1 ? a.read(p).x : many[0].read(p).x);
"""
    ),
    "functions": (
        """
  put(pick(a, b, i).read(p).x, i > 1 ? a.read(p).x : b.read(p).x);
  texture2d<float> t = pick(b, many[i % 3], i);
  put(t.read(p).x, i > 1 ? b.read(p).x : many[i % 3].read(p).x);
  array<texture2d<float>, 2> two = {b, many[1]};
  put(element(two, p, i & 1).x, (i & 1 ? many[1].read(p).x : b.read(p).x) + b.read(p).x);
"""
    ),
}
# OpenGL output has a combined sampler for each pair of a texture and a sampler, and the test gives each other texels.
SAMPLERS = {
    "sampler": (
        """
  put(a.sample(i > 1 ? near : far, float2(p), level(0)).x, a.read(uint2(0)).x);
  sampler s = i > 1 ? near : far;
  put((i & 1 ? a : b).sample(s, float2(p), level(0)).x, i & 1 ? a.read(uint2(0)).x : b.read(uint2(0)).x);
  const array<sampler, 2> two = {near, far};
  put(many[i % 3].sample(two[i & 1], float2(p), level(0)).x, many[i % 3].read(uint2(0)).x);
"""
    ),
}
COUNT = 6


def kernel(reads):
    pairs = reads.count("put(")
    for pair in range(pairs):
        reads = reads.replace("put(", f"out[n + {pair}] = float2(", 1)
    return PARAMETERS.replace("PAIRS", str(pairs)) + reads + "}\n", pairs


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("reads", {**READS, **SAMPLERS})
def test_a_variable_reads_the_texture_it_names(tmp_path, reads, target):
    source, pairs = kernel({**READS, **SAMPLERS}[reads])
    if target == "opengl" and reads in SAMPLERS:
        check(translate(tmp_path, source, target), target, "compute")
        return
    [values] = kernel_values(
        tmp_path, source, target, [("f", [-1.0] * (COUNT * pairs * 2))], COUNT
    )
    read, expected = values[::2], values[1::2]
    assert read == pytest.approx(expected, abs=1e-5)
    # The textures hold different texels, so another texture would show.
    assert len(set(expected)) > 2


IMAGES = """
#include <metal_stdlib>
using namespace metal;
kernel void k(texture2d<float, access::write> a [[texture(0)]], texture2d<float, access::write> b [[texture(1)]],
              constant uint& c [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
  (c > 1 ? a : b).write(float4(1), p);
  texture2d<float, access::write> t = c > 2 ? a : b;
  t.write(float4(2, 0, 0, t.get_width()), p + 1);
  if (c > 3) { t = a; }
  t.write(float4(3), p + 2);
}
"""
FRAGMENT = """
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float2 uv; float m; };
struct U { uint mode; };
float4 blur(texture2d<float> t, sampler s, float2 uv) {
  float4 sum = 0;
  for (int i = 0; i < 3; i++) { sum += t.sample(s, uv + 0.1 * i); }
  return sum / 3;
}
fragment float4 f(V v [[stage_in]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]],
                  depth2d<float> d [[texture(2)]], depth2d<float> e [[texture(3)]], sampler s [[sampler(0)]],
                  constant U& u [[buffer(0)]]) {
  constexpr sampler less(filter::linear, compare_func::less);
  STATEMENTS
}
"""


def translate(tmp_path, source, target):
    path = tmp_path / "chosen.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def check(code, target, stage):
    language = VALIDATORS.get(target, target)
    if validators.missing(language):
        pytest.skip(f"no {language} compiler")
    verdict = validators.validate(language, code, stage)
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", TARGETS)
def test_a_chosen_image_is_written(tmp_path, target):
    check(translate(tmp_path, IMAGES, target), target, "compute")


# A sample at the level that the neighbouring pixels give is made for both textures.
SAMPLES = {
    "sample": ("return (v.m > 0.5 ? a : b).sample(s, v.uv);", 1),
    "bias": ("return (v.m > 0.5 ? a : b).sample(s, v.uv, bias(1.0));", 1),
    "compare": ("return (v.m > 0.5 ? d : e).sample_compare(less, v.uv, 0.5);", 1),
    "function": ("return blur(v.m > 0.5 ? a : b, s, v.uv);", 1),
    "variable": (
        "texture2d<float> t = a; if (v.m > 0.2) { t = b; } return t.sample(s, v.uv);",
        1,
    ),
    # These read one texture: every pixel of the draw takes the same one, or the level is known.
    "uniform": ("return (u.mode > 1 ? a : b).sample(s, v.uv);", 0),
    "uniform_choice": (
        "return u.mode > 1 ? d.sample_compare(less, v.uv, 0.5) : e.sample_compare(less, v.uv, 0.5);",
        0,
    ),
    "uniform_compare": (
        "return (u.mode > 1 ? d : e).sample_compare(less, v.uv, 0.5);",
        0,
    ),
    "level": ("return (v.m > 0.5 ? a : b).sample(s, v.uv, level(0));", 0),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("sample", SAMPLES)
def test_a_fragment_shader_samples_with_derivatives(tmp_path, sample, target):
    statements, both = SAMPLES[sample]
    code = translate(tmp_path, FRAGMENT.replace("STATEMENTS", statements), target)
    if target in ("directx", "slang"):
        assert code.count("select(") == both
        assert code.count(" ? ") == 1 - both
    check(code, target, "fragment")


@pytest.mark.parametrize("target", ["metal", "cgl"])
def test_languages_with_handles_keep_the_variable(tmp_path, target):
    source, _pairs = kernel(READS["swapped"])
    code = translate(tmp_path, source, target)
    assert "source = other" in code
