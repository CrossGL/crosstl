"""Slang output of private globals, arrays of arrays, bound structure uniforms and signed system values."""

from __future__ import annotations

import pytest

import crosstl

WGSL_GLOBALS = """struct Params { scale: f32, transform: mat3x3<f32> }
@group(1) @binding(3) var<uniform> params: Params;
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
var<private> start: f32 = 2.0;
var<private> total: f32;
fn add(x: f32) { total = total + x; }
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    add(start);
    let v = params.transform * vec3<f32>(params.scale, total, 1.0);
    o[id.x] = v.x;
}
"""

WGSL_ARRAYS = """@group(0) @binding(0) var<storage, read_write> o: array<f32>;
fn last(t: array<array<f32, 3>, 2>) -> f32 { return t[1][2]; }
@compute @workgroup_size(1)
fn main() { o[0] = last(array<array<f32, 3>, 2>(array<f32, 3>(1.0, 2.0, 3.0), array<f32, 3>(4.0, 5.0, 6.0))); }
"""

METAL_VERTEX = """#include <metal_stdlib>
using namespace metal;
vertex float4 main0(uint i [[vertex_id]], uint base [[base_vertex]]) { return float4(float(i - base)); }
"""


def _slang(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="slang", format_output=False)


def test_initialized_and_written_globals_are_static(tmp_path):
    code = _slang(tmp_path, "globals.wgsl", WGSL_GLOBALS)
    assert "static float start = 2.0" in code
    assert "static float total" in code


def test_structure_uniform_keeps_its_descriptor(tmp_path):
    code = _slang(tmp_path, "globals.wgsl", WGSL_GLOBALS)
    assert "[[vk::binding(3, 1)]] ConstantBuffer<Params> params" in code
    assert "mul(" in code


def test_array_of_arrays_constructor_names_the_inner_size_first(tmp_path):
    assert "float[3][2](" in _slang(tmp_path, "arrays.wgsl", WGSL_ARRAYS)


def test_unsigned_base_vertex(tmp_path):
    code = _slang(tmp_path, "vertex.metal", METAL_VERTEX)
    assert "uint base : SV_StartVertexLocation" in code


@pytest.mark.parametrize("value", ["scale", "scale * 2.0"])
def test_read_only_uniform_scalar_stays_a_uniform(tmp_path, value):
    source = f"""shader P {{
    uniform float scale;
    fragment {{ vec4 main() @gl_FragColor {{ return vec4({value}); }} }}
}}
"""
    assert "static float scale" not in _slang(tmp_path, "uniform.cgl", source)
