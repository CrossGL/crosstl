"""Depth textures that are sampled without a comparison, unused storage images and ``modf`` and ``frexp`` forms."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

COMPILERS = {
    "wgsl": ["naga", "out.wgsl"],
    "slang": ["slangc", "out.slang", "-target", "spirv", "-o", "out.spv"],
}
SAMPLES = """#include <metal_stdlib>
using namespace metal;
float pick(depth2d<float> d, sampler s, float2 uv) { return d.sample(s, uv, level(uv.x)); }
kernel void k(depth2d<float> d [[texture(0)]], depth2d_array<float> a [[texture(1)]],
              depthcube<float> c [[texture(2)]], sampler s [[sampler(0)]], device float* o [[buffer(0)]]) {
    o[0] = d.sample(s, float2(0.5)) + d.read(uint2(1, 1), 1);
    o[1] = a.sample(s, float2(0.5), 2) + c.sample(s, float3(1)) + a.sample(s, float2(0.5), 1, level(2));
    o[2] = pick(d, s, float2(0.25)) + d.gather(s, float2(0.5)).x;
}
"""
MIXED = """#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float2 uv; };
fragment float4 f(V v [[stage_in]], depth2d<float> d [[texture(0)]], sampler s [[sampler(0)]],
                  sampler c [[sampler(1)]]) {
    return float4(d.sample(s, v.uv), d.sample_compare(c, v.uv, 0.5), d.sample(s, v.uv, level(0)),
                  d.gather(s, v.uv).x);
}
"""
UNUSED = """RWTexture2D<float4> t : register(u0); RWStructuredBuffer<uint> o : register(u1);
[numthreads(1,1,1)] void main(uint3 i : SV_DispatchThreadID) { o[i.x] = 1; }
"""
PARTS = """shader M {
    layout(set = 0, binding = 0) buffer B { vec4 o[]; };
    compute {
        layout(local_size_x = 1) in;
        void main() {
            ivec2 whole; vec2 f = modf(o[1].xy, whole);
            float e; float m = frexp(o[1].z, e);
            o[0] = vec4(f, vec2(whole)); o[2] = vec4(m, e, 0.0, 0.0);
        }
    }
}
"""


def _translate(tmp_path, source, name, target):
    (tmp_path / name).write_text(source, encoding="utf-8")
    code = crosstl.translate(str(tmp_path / name), target, format_output=False)
    (tmp_path / f"out.{target}").write_text(code, encoding="utf-8")
    command = COMPILERS[target]
    if shutil.which(command[0]):
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr + result.stdout
    return code


@pytest.mark.parametrize("target", ["wgsl", "slang"])
@pytest.mark.parametrize("source", [SAMPLES, MIXED], ids=["samples", "mixed"])
def test_depth_textures_are_sampled(tmp_path, target, source):
    _translate(tmp_path, source, "in.metal", target)


def test_wgsl_keeps_the_depth_texture_types(tmp_path):
    code = _translate(tmp_path, SAMPLES, "in.metal", "wgsl")
    for declared in (
        "texture_depth_2d",
        "texture_depth_2d_array",
        "texture_depth_cube",
    ):
        assert f": {declared};" in code


def test_wgsl_gives_unused_storage_images_an_access(tmp_path):
    code = _translate(tmp_path, UNUSED, "in.compute.hlsl", "wgsl")
    assert "texture_storage_2d<" in code and ", write>" in code


def test_slang_modf_and_frexp_write_other_types(tmp_path):
    _translate(tmp_path, PARTS, "in.cgl", "slang")
