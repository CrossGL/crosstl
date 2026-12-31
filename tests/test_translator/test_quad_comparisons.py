"""Depth comparisons at a chosen level of detail in WGSL fragment shaders (``semantics/quad_comparisons.py``)."""

import json
import math
import re
import subprocess
from pathlib import Path

import pytest

import crosstl
from crosstl.translator.semantics.quad_comparisons import (
    QuadComparisonUnsupportedError,
)
from tools.coverage import tint, validators

DRAW = Path(__file__).with_name("wgsl_depth_levels.mjs")


def _translated(tmp_path, code, suffix=".hlsl", target="wgsl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(code)
    return crosstl.translate(str(path), target)


def _accepted(code):
    if validators.available("wgsl"):
        result = validators.validate("wgsl", code, "fragment")
        assert result.accepted, result.log


# Each comparison reads its texel's depth with thirteen references: it passes where the depth is not smaller.
READ = """
float {name}({place} uv, {operands}) {{
    float found = 0.0;
    float part = 0.5;
    for (int i = 0; i < 13; i++) {{
        found += part * shadow.{call};
        part *= 0.5;
    }}
    return found * 8192.0;
}}
"""
DRAWN = """
{texture} shadow : register(t0);
SamplerComparisonState less : register(s0);
cbuffer Draw : register(b0) {{ float level; float slope; float scale; float shift; float axis; float side; }};
struct Input {{ float4 position : SV_Position; float4 at : TEXCOORD0; }};
{reads}
{steps} turned(float2 m) {{ return {turned}; }}
float4 main(Input input) : SV_Target {{
    float2 pixel = floor(input.position.xy);
    {place} uv = {coordinate};
    float own = level + slope * fmod(pixel.x + 3.0 * pixel.y, 5.0);
    float change = {change} * exp2(own) / 16.0;
    return float4(at_level(uv, own), with_change(uv, turned(float2(change, 0.0)), turned(float2(0.0, change * 0.5))),
                  with_bias(uv, level), own);
}}
"""
ON_CUBE = (
    "axis < 0.5 ? float3(0.0, m) : axis < 1.5 ? float3(m.x, 0.0, m.y) : float3(m, 0.0)"
)
AROUND = (
    "scale * (turned(input.at.xy * 2.0 - 1.0) + side * float3(axis < 0.5 ? 1.0 : 0.0, "
    "axis > 0.5 && axis < 1.5 ? 1.0 : 0.0, axis > 1.5 ? 1.0 : 0.0))"
)
SHAPES = {
    "2d": ("Texture2D<float>", "float2", "float2", "input.at.xy * scale + shift"),
    "2d-array": (
        "Texture2DArray<float>",
        "float3",
        "float2",
        "float3(input.at.xy * scale + shift, fmod(pixel.x, 6.0))",
    ),
    "cube": ("TextureCube<float>", "float3", "float3", AROUND),
    "cube-array": (
        "TextureCubeArray<float>",
        "float4",
        "float3",
        f"float4({AROUND}, 0.0)",
    ),
}


def _program(view):
    texture, place, steps, coordinate = SHAPES[view]
    reads = [
        ("at_level", "float own", "SampleCmpLevel(less, uv, found + part, own)"),
        (
            "with_change",
            f"{steps} right, {steps} down",
            "SampleCmpGrad(less, uv, found + part, right, down)",
        ),
        ("with_bias", "float bias", "SampleCmpBias(less, uv, found + part, bias)"),
    ]
    cube = view.startswith("cube")
    return DRAWN.format(
        texture=texture,
        reads="".join(
            READ.format(name=name, place=place, operands=operands, call=call)
            for name, operands, call in reads
        ),
        steps=steps,
        turned=ON_CUBE if cube else "m",
        place=place,
        coordinate=coordinate,
        change="2.0 * scale" if cube else "1.0",
    )


def _face(direction):
    """The face of a cube and the place on it (WGSL's cube maps are Direct3D's)."""
    x, y, z = direction
    size = max(map(abs, direction))
    if abs(z) == size:
        face, s, t = (4, x, -y) if z > 0 else (5, -x, -y)
    elif abs(y) == size:
        face, s, t = (2, x, z) if y > 0 else (3, x, -z)
    else:
        face, s, t = (0, -z, -y) if x > 0 else (1, z, -y)
    return face, ((s / size + 1) / 2, (t / size + 1) / 2)


def _texel(place, layer, level):
    level = min(4, max(0, math.ceil(level + 0.5) - 1))
    size = 16 >> level
    x, y = (math.floor(part * size) % size for part in place)
    return 256 * (5 * layer + level) + x + size * y


def _expected(view, draw, x, y):
    level, slope, scale, shift, axis, side = draw
    at = (x + 0.5) / 8, (y + 0.5) / 8
    own = level + slope * ((x + 3 * y) % 5)
    if view.startswith("cube"):
        direction = [2 * part - 1 for part in at]
        direction.insert(axis, side)
        layer, place = _face(direction)
        implicit = 1.0  # A face of 16 texels over 8 pixels.
    else:
        layer = x % 6 if view == "2d-array" else 0
        place = [part * scale + shift for part in at]
        implicit = math.log2(2 * scale)
    chosen = _texel(place, layer, own)
    return [chosen, chosen, _texel(place, layer, implicit + level)]


@pytest.mark.skipif(not tint.command(), reason="Dawn is unavailable")
@pytest.mark.parametrize("view", sorted(SHAPES))
def test_a_comparison_reads_the_chosen_level(tmp_path, view):
    code = _translated(tmp_path, _program(view))
    bindings = {
        "uniform" if space else "sampler" if "sampler" in kind else "texture": int(slot)
        for slot, space, kind in re.findall(
            r"@binding\((\d+)\)\s*var(<uniform>)? \w+: (\w+)", code
        )
    }
    sides = [(0, 0)]
    if view.startswith("cube"):
        sides = [(axis, side) for axis in range(3) for side in (1, -1)]
    # Levels that differ from pixel to pixel, level 0 and less, and a level between two others.
    draws = [
        [*values, *side]
        for side in sides
        for values in ([0, 1, 1, 0.01], [-1, 0.7, 2, -0.4], [2.2, 0, 1.5, 0.01])
    ]
    node, _, package = tint.command()
    job = {
        "code": code,
        "view": view,
        "location": int(re.search(r"@location\((\d+)\) at", code)[1]),
        "bindings": bindings,
        "draws": draws,
    }
    drawn = subprocess.run(
        [node, str(DRAW), package],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert drawn.returncode == 0, drawn.stderr[-1500:]
    images = json.loads(drawn.stdout)
    if isinstance(images, dict):
        pytest.skip(images["skipped"])
    for draw, image in zip(draws, images):
        for y in range(8):
            for x in range(8):
                start = 4 * (8 * y + x)
                got = image[start : start + 3]
                assert got == _expected(view, draw, x, y), (draw, x, y)


HEAD = """
Texture2D<float> shadow : register(t0);
Texture2D<float> many[4] : register(t4);
SamplerComparisonState less : register(s0);
cbuffer Draw : register(b0) { float level; int count; int which; };
struct Input { float4 position : SV_Position; float3 at : TEXCOORD0; nointerpolation int id : ID; };
static float kept;
float far(float3 at) { return shadow.SampleCmpLevel(less, at.xy, at.z, level); }
float early(float3 at) { if (at.x > 0.5) return 1.0; return far(at); }
float late(float3 at) { float lit = far(at); if (at.x > 0.5) return 1.0; return lit; }
float some(float3 at, int n) { float lit = 0.0; for (int k = 0; k < n; k++) lit += far(at * float(k)); return lit; }
float noisy(float3 at) { kept += 1.0; return far(at); }
float lit(Input input) { float3 at = input.at; float r = 0.0; %s }
float4 main(Input input) : SV_Target { return lit(input) + kept; }
"""
TOGETHER = {
    "plain": "return far(at);",
    "uniform-branch": "if (level > 1.0) r = far(at); return r;",
    "after-discard": "if (at.x > 0.5) discard; return far(at);",
    "return-behind-it": "return late(at) + far(at);",
    "loops": "for (int k = 0; k < 3; k++) r += some(at + float(k), count); return r;",
    "after-an-uneven-loop": (
        "for (int k = 0; k < 3; k++) { if (at.x > 0.2) break; r += 1.0; } return r + far(at);"
    ),
    "selected-value": "return at.x > 0.5 ? far(at) : at.y > 0.5 ? some(at, 2) : 1.0;",
    "uniform-switch": (
        "switch (which) { case 0: r = far(at); break; default: break; } return r;"
    ),
    "element": "return many[2].SampleCmpLevel(less, at.xy, at.z, level);",
    "uniform-element": "return many[which].SampleCmpLevel(less, at.xy, at.z, level);",
    "bias-in-a-branch": (
        "if (at.x > 0.5) r = shadow.SampleCmpBias(less, at.xy, at.z, 1.0); return r;"
    ),
    "offsets": (
        "return shadow.SampleCmpGrad(less, at.xy, at.z, at.xy, at.yz, int2(1, -2)) "
        "+ shadow.SampleCmpBias(less, at.xy, at.z, 1.0, int2(2, 1)) "
        "+ shadow.SampleCmpLevel(less, at.xy, at.z, level, int2(1, -2));"
    ),
    "level-zero-anywhere": (
        "if (at.x > 0.5) r = shadow.SampleCmpLevel(less, at.xy, at.z, 0.0); return r;"
    ),
}
APART = {
    "varying-branch": "if (at.x > 0.5) r = far(at); return r;",
    "after-a-return": "if (at.x > 0.5) return 1.0; return far(at);",
    "return-in-a-helper": "return early(at);",
    "varying-count": "return some(at, int(at.x * 4.0));",
    "uneven-break": (
        "for (int k = 0; k < 3; k++) { r += far(at); if (r > 1.0) break; } return r;"
    ),
    "uneven-continue": (
        "for (int k = 0; k < 3; k++) { if (at.x > 0.5) continue; r += far(at); } return r;"
    ),
    "uneven-return": (
        "for (int k = 0; k < 3; k++) { if (far(at) > 0.5) return 1.0; } return r;"
    ),
    "right-operand": "return (at.x > 0.5 && far(at) > 0.5) ? 1.0 : 0.0;",
    "effect-in-a-choice": "return at.x > 0.5 ? noisy(at) : 1.0;",
    "varying-switch": (
        "switch (input.id) { case 0: r = far(at); break; default: break; } return r;"
    ),
}


@pytest.mark.parametrize("form", sorted(TOGETHER))
def test_whole_quads_compare_at_the_level(tmp_path, form):
    _accepted(_translated(tmp_path, HEAD % TOGETHER[form]))


@pytest.mark.parametrize("form", sorted(APART))
def test_a_comparison_that_some_pixels_skip_is_refused(tmp_path, form):
    with pytest.raises(QuadComparisonUnsupportedError, match="not every pixel"):
        _translated(tmp_path, HEAD % APART[form])


@pytest.mark.parametrize("call", ["SampleCmpLevel", "SampleCmpBias"])
def test_pixels_that_may_choose_other_textures_are_refused(tmp_path, call):
    body = f"return many[NonUniformResourceIndex(input.id)].{call}(less, at.xy, at.z, 1.0);"
    with pytest.raises(QuadComparisonUnsupportedError, match="different textures"):
        _translated(tmp_path, HEAD % body)


def test_a_kernel_has_no_quads(tmp_path):
    code = (
        "Texture2D<float> t; SamplerComparisonState s; RWStructuredBuffer<float> o;\n"
        "[numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {\n"
        "  o[i.x] = t.SampleCmpLevel(s, float2(0.5, 0.5), 0.5, LEVEL); }"
    )
    assert "textureSampleCompareLevel(" in _translated(
        tmp_path, code.replace("LEVEL", "0.0")
    )
    with pytest.raises(QuadComparisonUnsupportedError, match="another stage"):
        _translated(tmp_path, code.replace("LEVEL", "1.0"))


SOURCES = {
    ".frag": (
        """#version 460
#extension GL_EXT_texture_shadow_lod : require
layout(binding = 0) uniform sampler2DShadow t;
layout(binding = 1) uniform samplerCubeShadow c;
layout(binding = 2) uniform sampler2DArrayShadow a;
layout(binding = 3) uniform sampler1DShadow o;
layout(location = 0) in vec4 at;
layout(location = 0) out vec4 color;
float far(vec3 p) { return textureLod(t, p, at.w); }
void main() {
    color = vec4(far(at.xyz) + textureGrad(t, at.xyz, at.xy, at.yz),
                 texture(c, at, 1.0) + textureGrad(c, at, at.xyz, at.yzw),
                 textureLod(a, at, 1.0) + texture(t, at.xyz, 2.0) + textureProjLod(t, at, 2.0),
                 textureLod(o, at.xyz, 1.5) + textureLodOffset(t, at.xyz, 1.0, ivec2(1, 2)) + gl_FragCoord.x);
}
"""
    ),
    ".metal": (
        """#include <metal_stdlib>
using namespace metal;
struct V { float4 position [[position]]; float4 at; };
fragment float4 shade(V v [[stage_in]], depth2d<float> t [[texture(0)]], depthcube<float> c [[texture(1)]],
                      depth2d_array<float> a [[texture(2)]], sampler s [[sampler(0)]]) {
  float x = t.sample_compare(s, v.at.xy, v.at.z, level(v.at.w));
  float y = t.sample_compare(s, v.at.xy, v.at.z, gradient2d(v.at.xy, v.at.yz), int2(1, 2));
  return float4(x, y, c.sample_compare(s, v.at.xyz, v.at.z, level(2.0)),
                a.sample_compare(s, v.at.xy, 1, v.at.z, bias(1.0)));
}
"""
    ),
    ".slang": (
        """
Texture2D<float> t;
SamplerComparisonState s;
struct V { float4 position : SV_Position; float4 at : AT; };
[shader("fragment")] float4 shade(V v) : SV_Target {
    return t.SampleCmpLevel(s, v.at.xy, v.at.z, v.at.w)
        + t.SampleCmpGrad(s, v.at.xy, v.at.z, ddx(v.at.xy), ddy(v.at.xy));
}
"""
    ),
    ".cgl": (
        """
shader M {
    sampler2DShadow t @binding(0);
    struct V { vec4 at @TEXCOORD0; };
    fragment {
        vec4 main(V v) @ gl_FragColor {
            float lit = textureCompareLod(t, v.at.xy, v.at.z, v.at.w);
            lit += textureCompareGrad(t, v.at.xy, v.at.z, v.at.xy, v.at.zw);
            return vec4(lit + textureCompareLodOffset(t, v.at.xy, v.at.z, 1.5, ivec2(1, 2)));
        }
    }
}
"""
    ),
}


@pytest.mark.parametrize("suffix", sorted(SOURCES))
def test_every_language_chooses_the_level(tmp_path, suffix):
    code = _translated(tmp_path, SOURCES[suffix], suffix)
    assert len(re.findall(r"cgl_quad_pixel = \w+(?:\.\w+)?\.xy;", code)) == 1
    _accepted(code)
