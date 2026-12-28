"""Types that GLSL output needs for its operands: built-in variables, enumerators and array elements."""

import pytest

import crosstl
from tools.coverage import validators

BARYCENTRIC = """#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) out vec4 o;
void main() {
    o = vec4(2 * gl_BaryCoordEXT.z, 3 * gl_BaryCoordNoPerspEXT.xy, 1.0);
}
"""
ENUMERATORS = """#include <metal_stdlib>
using namespace metal;
enum Kind { First, Second, Count };
kernel void run(device uint* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    uint total = Second;
    float scale = Second;
    for (uint k = 0; k < Count; ++k) total += k | Second;
    total ^= Second;
    out[id] = total + (id == Second ? Second : id) + uint(scale * Second);
}
"""
ARRAY = """#version 450
layout(location = 0) flat in uint u;
layout(location = 0) out vec4 o;
void main() {
    float a[3];
    a = float[3](1, u, 2u);
    o = vec4(a[0], a[1], a[2], 1.0);
}
"""
HULL = """struct Corner { float4 place : SV_POSITION; };
struct Control { float4 place : SV_POSITION; float weights[4] : TEXCOORD1; };
struct Factors { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
Factors constants() { Factors f = (Factors)0; f.inside = 2; return f; }
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")]
[outputcontrolpoints(3)] [patchconstantfunc("constants")]
Control main(InputPatch<Corner, 3> corners, uint i : SV_OutputControlPointID) {
    Control c = (Control)0;
    c.place = corners[i].place;
    return c;
}
"""


def translate(tmp_path, source, name, backend, stage):
    path = tmp_path / name
    path.write_text(source)
    source_backend = "hlsl" if name.endswith("hlsl") else None
    generated = crosstl.translate(
        str(path), backend=backend, format_output=False, source_backend=source_backend
    )
    if validators.available("glsl"):
        verdict = validators.validate("glsl", generated, stage)
        assert verdict.accepted, verdict.log
    return generated


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_barycentric_coordinates_keep_their_components(tmp_path, backend):
    generated = translate(tmp_path, BARYCENTRIC, "s.frag", backend, "fragment")
    two, three = ("2.0", "3.0") if backend == "gles" else ("2", "3")
    assert (
        f"vec4(({two} * gl_BaryCoordEXT.z), ({three} * gl_BaryCoordNoPerspEXT.xy), 1.0)"
        in generated
    )


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_enumerators_are_converted_as_integers(tmp_path, backend):
    generated = translate(tmp_path, ENUMERATORS, "s.metal", backend, "compute")
    assert "k < uint(Kind_Count)" in generated
    assert "uint total = uint(Kind_Second);" in generated
    assert "float scale = float(Kind_Second);" in generated


@pytest.mark.parametrize("backend", ["opengl", "gles", "webgl"])
def test_array_elements_are_converted_to_their_type(tmp_path, backend):
    generated = translate(tmp_path, ARRAY, "s.frag", backend, "fragment")
    assert "float(" in generated


def test_the_zero_of_an_array_member_has_its_type(tmp_path):
    generated = translate(tmp_path, HULL, "s.tesc.hlsl", "gles", "tessellation-control")
    assert "float[4](0.0, 0.0, 0.0, 0.0)" in generated
