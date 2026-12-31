"""A pixel shader that promises where its depth moves reads its position at the centroid.

DXC refuses ``SV_DepthLessEqual`` and ``SV_DepthGreaterEqual`` next to a plain ``SV_Position`` input: "Interpolation mode
for PS input position must be linear_noperspective_centroid or linear_noperspective_sample when outputting oDepthGE or
oDepthLE and not running at sample frequency".
"""

import re
import shutil
import subprocess

import pytest

import crosstl

METAL = """
#include <metal_stdlib>
using namespace metal;
struct Varying { float4 place [[position]]; float2 uv; };
struct Shaded { float4 color [[color(0)]]; float depth [[depth(less)]]; };
vertex Varying lift(uint id [[vertex_id]]) {
    Varying out;
    out.place = float4(id & 1, id >> 1, 0.5, 1.0);
    out.uv = out.place.xy;
    return out;
}
fragment Shaded shade(Varying in [[stage_in]]) {
    return { in.place * in.uv.x, in.place.z * 0.5f };
}
"""
METAL_PARAMETER = """
#include <metal_stdlib>
using namespace metal;
struct Depth { float depth [[depth(greater)]]; };
fragment Depth shade(float4 place [[position]]) { return { place.z + 0.25f }; }
"""
GLSL = """#version 450
layout(depth_less) out float gl_FragDepth;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() { color = gl_FragCoord * uv.x; gl_FragDepth = gl_FragCoord.z * 0.5; }
"""
HLSL = """
[shader("pixel")]
float main(noperspective sample float4 place : SV_Position) : SV_DepthLessEqual { return place.z * 0.5; }
"""


def _hlsl(tmp_path, source, suffix):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def _compile(tmp_path, code, *entries):
    dxc = shutil.which("dxc")
    if dxc is None:
        return
    path = tmp_path / "probe_out.hlsl"
    path.write_text(code, encoding="utf-8")
    for profile, entry in entries:
        result = subprocess.run(
            [dxc, "-T", profile, "-E", entry, str(path)]
            + ["-Fo", str(tmp_path / f"{entry}.dxil")],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{result.stderr}\n{code}"


def _position(code):
    found = re.findall(r"([\w ]*)\bfloat4 \w+\s*:\s*SV_Position", code, re.IGNORECASE)
    assert found, code
    return {tuple(sorted(modifiers.split())) for modifiers in found}


@pytest.mark.parametrize(
    "source, suffix, stages",
    [
        (METAL, ".metal", [("vs_6_0", "VSMain"), ("ps_6_0", "PSMain")]),
        (METAL_PARAMETER, ".metal", [("ps_6_0", "PSMain")]),
        (GLSL, ".frag", [("ps_6_0", "PSMain")]),
    ],
    ids=["structure", "parameter", "glsl"],
)
def test_position_is_read_at_the_centroid(tmp_path, source, suffix, stages):
    code = _hlsl(tmp_path, source, suffix)
    assert _position(code) == {("centroid", "noperspective")}
    _compile(tmp_path, code, *stages)


def test_position_of_each_sample_stays(tmp_path):
    code = _hlsl(tmp_path, HLSL, ".hlsl")
    assert _position(code) == {("noperspective", "sample")}
    _compile(tmp_path, code, ("ps_6_0", "PSMain"))


def test_plain_depth_reads_the_position_as_before(tmp_path):
    code = _hlsl(tmp_path, METAL.replace("depth(less)", "depth(any)"), ".metal")
    assert _position(code) == {()}
    _compile(tmp_path, code, ("ps_6_0", "PSMain"))
