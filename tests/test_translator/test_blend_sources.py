"""The two sources of dual-source blending keep their places: SV_Target0 and SV_Target1 in HLSL."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

GLSL = """#version 450
layout(location = 0, index = 0) out vec4 colour;
layout(location = 0, index = 1) out vec4 weight;
{extra}
layout(location = 0) in vec4 tint;
void main() {{ colour = tint; weight = tint.wwww; {body} }}
"""
HLSL = """struct Output {
  [[vk::location(0), vk::index(0)]] float4 colour : SV_Target0;
  [[vk::location(0), vk::index(1)]] float4 weight : SV_Target1;
  float depth : SV_Depth;
};
Output main(float4 tint : TEXCOORD0) {
  Output o;
  o.colour = tint;
  o.weight = tint.wwww;
  o.depth = tint.x;
  return o;
}
"""
METAL = """#include <metal_stdlib>
using namespace metal;
struct Output { float4 colour [[color(0), index(0)]]; float4 weight [[color(0), index(1)]]; };
fragment Output blend(float4 p [[position]]) { Output o; o.colour = p; o.weight = p.wwww; return o; }
"""


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"blend{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.fixture(params=["glsl", "hlsl", "metal"])
def program(request):
    return {
        "glsl": (GLSL.format(extra="", body=""), ".frag"),
        "hlsl": (HLSL, ".hlsl"),
        "metal": (METAL, ".metal"),
    }[request.param]


def test_hlsl_output_writes_the_second_source_to_render_target_1(tmp_path, program):
    text = _translate(tmp_path, *program, "directx")
    assert re.search(r"float4 colour\s*:\s*SV_TARGET;", text)
    assert re.search(r"float4 weight\s*:\s*SV_TARGET1;", text)


def test_every_target_with_an_index_keeps_it(tmp_path, program):
    glsl = _translate(tmp_path, *program, "opengl")
    assert "layout(location = 0, index = 0) out vec4 colour;" in glsl
    assert "layout(location = 0, index = 1) out vec4 weight;" in glsl
    metal = _translate(tmp_path, *program, "metal")
    assert "colour [[color(0), index(0)]]" in metal
    assert "weight [[color(0), index(1)]]" in metal


@pytest.mark.skipif(shutil.which("dxc") is None, reason="needs dxc")
def test_dxc_places_both_sources(tmp_path, program):
    path = tmp_path / "out.hlsl"
    text = _translate(tmp_path, *program, "directx")
    path.write_text(text)
    entry = re.search(r"(\w+)\(float4 |(\w+)\(FragmentInput ", text)
    entry = entry.group(1) or entry.group(2)
    command = ["dxc", "-T", "ps_6_0", "-E", entry, str(path)]
    direct3d = subprocess.run(command, capture_output=True, text=True)
    assert direct3d.returncode == 0, direct3d.stderr
    vulkan = subprocess.run([*command, "-spirv"], capture_output=True, text=True)
    assert vulkan.returncode == 0, vulkan.stderr
    assert "out_var_SV_TARGET1 Location 0" in vulkan.stdout
    assert "out_var_SV_TARGET1 Index 1" in vulkan.stdout


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (
            GLSL.format(
                extra="layout(location = 1) out vec4 other;", body="other = tint;"
            ),
            "render target 1, where 'other' is",
        ),
        (
            GLSL.format(extra="", body="").replace(
                "location = 0, i", "location = 2, i"
            ),
            "only for render target 0",
        ),
    ],
)
def test_hlsl_output_refuses_what_direct3d_cannot_blend(tmp_path, source, reason):
    with pytest.raises(Exception, match=reason) as error:
        _translate(tmp_path, source, ".frag", "directx")
    assert (
        error.value.project_diagnostic_code
        == "project.translate.directx-blend-source-unsupported"
    )


def test_an_index_that_names_another_render_target_is_refused(tmp_path):
    source = HLSL.replace("vk::index(1)", "vk::index(0)")
    with pytest.raises(Exception, match="vk::index"):
        _translate(tmp_path, source, ".hlsl", "cgl")
