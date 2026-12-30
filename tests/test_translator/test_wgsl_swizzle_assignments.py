"""Assignments to several components of a vector in WGSL output.

HLSL, GLSL (GLSL 4.60 section 5.8) and MSL read the whole right side, and find the object that is assigned to, once
before they write a component. WGSL cannot assign to a swizzle, so the generator writes the components one by one.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

NAGA = shutil.which("naga")

GLSL = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { vec4 items[]; };
int calls = 0;
int next() { return calls++; }
mat2 turn(float a) { return mat2(cos(a), sin(a), -sin(a), cos(a)); }
void main() {
    vec3 v = items[0].xyz;
    float s = items[1].x;
    %s
    items[2].xyz = v;
}
"""

HLSL = """
RWStructuredBuffer<float> result : register(u0);
cbuffer Input : register(b0) { float4 a; };

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float3 v = a.xyz;
    v.zx *= v.xz;
    result[0] = v.x;
    result[1] = v.z;
}
"""


def _wgsl(tmp_path, source, suffix, **options):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source, encoding="utf-8")
    wgsl = crosstl.translate(str(path), backend="wgsl", format_output=False, **options)
    if NAGA:
        output = tmp_path / "probe.wgsl"
        output.write_text(wgsl, encoding="utf-8")
        checked = subprocess.run(
            [NAGA, str(output)], capture_output=True, text=True, timeout=60
        )
        assert checked.returncode == 0, checked.stderr + wgsl
    return " ".join(wgsl.split())


def _glsl(tmp_path, statement):
    return _wgsl(tmp_path, GLSL % statement, ".comp")


def test_a_compound_assignment_reads_its_right_side_before_it_writes(tmp_path):
    flat = _wgsl(tmp_path, HLSL, ".hlsl", source_backend="directx")
    assert (
        "let v_zx: vec2<f32> = (v.zx * v.xz); v.z = (v_zx).x; v.x = (v_zx).y;" in flat
    ), flat


@pytest.mark.parametrize(
    "statement, expected",
    [
        # A scalar that is itself one of the components.
        ("v.xy *= v.x;", "let v_xy: vec2<f32> = (v.xy * v.x);"),
        ("v.xy += s + v.y;", "let v_xy: vec2<f32> = (v.xy + (s + v.y));"),
        # A row vector times a matrix, as rotations are often written.
        ("v.xy *= turn(s);", "let v_xy: vec2<f32> = (v.xy * turn(s));"),
        ("v.rb -= v.bg;", "let v_xz: vec2<f32> = (v.rb - v.bg);"),
        ("items[0].yx /= items[0].x;", "(data.items[0].yx / data.items[0].x);"),
    ],
)
def test_the_new_value_is_complete_before_the_first_store(
    tmp_path, statement, expected
):
    flat = _glsl(tmp_path, statement)
    assert expected in flat, flat
    assert "*= " not in flat and "-= " not in flat and "/= " not in flat, flat


@pytest.mark.parametrize("statement", ["v.xz *= 3.0;", "v.xz *= s;"])
def test_a_scalar_the_stores_do_not_change_is_applied_to_each_component(
    tmp_path, statement
):
    value = statement.split("= ")[1].rstrip(";")
    assert f"v.x *= {value}; v.z *= {value};" in _glsl(tmp_path, statement)


def test_an_object_whose_index_has_side_effects_is_found_once(tmp_path):
    flat = _glsl(tmp_path, "items[next()].xy = vec2(3.0, 2.0);")
    assert flat.count("next()]") == 1, flat
    assert "_ref).x = " in flat and "_ref).y = " in flat, flat

    flat = _glsl(tmp_path, "items[next()].xy *= vec2(3.0, 2.0);")
    index = re.search(r"var (\w+): i32 = next\(\);", flat)[1]
    assert "next()]" not in flat, flat
    assert f"items[{index}].x = " in flat and f"items[{index}].y = " in flat, flat


def test_loop_headers_that_assign_to_several_components(tmp_path):
    flat = _glsl(tmp_path, "for (v.xy = v.yx; v.z < 3.0; v.zx = v.xz) { v.z += 1.0; }")
    assert "{ let v_xy: vec2<f32> = v.yx; v.x = (v_xy).x; v.y = (v_xy).y; loop {" in (
        flat
    ), flat
    assert (
        "continuing { let v_zx: vec2<f32> = v.xz; v.z = (v_zx).x; v.x = (v_zx).y; }"
        in flat
    ), flat
