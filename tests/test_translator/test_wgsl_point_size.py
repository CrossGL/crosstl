"""WGSL output drops a point size of one, the only size WebGPU draws, and refuses any other."""

import pytest

from crosstl import translate

GLSL = """#version 450
layout(location=0) in vec3 p;
void main() { gl_Position = vec4(p, 1); gl_PointSize = 1.0; }
"""
METAL = """#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float s [[point_size]]; float2 uv; };
vertex VO vs(uint i [[vertex_id]]) { return VO{float4(i, 0, 0, 1), 1.0, float2(3)}; }
"""


def _translate(tmp_path, source, name):
    path = tmp_path / name
    path.write_text(source)
    return translate(str(path), backend="wgsl", format_output=False)


def test_an_assigned_size_of_one_is_dropped(tmp_path):
    code = _translate(tmp_path, GLSL, "a.vert")

    assert "PointSize" not in code
    assert "@builtin(position)" in code


def test_a_constructed_size_of_one_is_dropped(tmp_path):
    code = _translate(tmp_path, METAL, "a.metal")

    assert "return VO(vec4<f32>(f32(i), 0, 0, 1), vec2<f32>(3));" in code
    assert "s: f32" not in code


@pytest.mark.parametrize(
    ("source", "name"),
    [
        (GLSL.replace("1.0;", "2.0;"), "a.vert"),
        (METAL.replace("1.0", "2.0"), "a.metal"),
    ],
)
def test_another_size_is_refused(tmp_path, source, name):
    with pytest.raises(Exception, match="gl_PointSize"):
        _translate(tmp_path, source, name)
