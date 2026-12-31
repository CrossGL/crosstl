"""Every value that a vertex shader writes arrives where the fragment shader reads it, in every target.

HLSL and Slang link by semantic, GLSL by location, Metal by name. The programs here write one number to each component,
through whole values, columns and elements, and the fragment shader returns four of them.
"""

import pytest

from tests import stage_link_helpers
from tests.stage_link_helpers import LINK_TARGETS, linked_pixels

CORNER = "float4(i % 3 == 1 ? 3 : -1, i % 3 == 2 ? 3 : -1, 0, 1)"

# Semantics without a location of their own, in another order, some left out.
ORDER = f"""
struct Out {{
    float4 p : SV_Position; float2 a : WORLDPOS; float3 n : NORMAL1; float4 c : TEXCOORD8; nointerpolation uint k : KEY;
}};
struct In {{ nointerpolation uint k : KEY; float4 c : TEXCOORD8; float3 n : normal1; }};
Out VSMain(uint i : SV_VertexID) {{
    Out o; o.p = {CORNER}; o.a = float2(1, 2); o.n = float3(3, 4, 5); o.c = float4(6, 7, 8, 9); o.k = 10; return o;
}}
float4 PSMain(In v) : SV_Target {{ return float4(v.k, v.c.w, v.n.y, v.c.x); }}
"""
# A matrix takes NORMAL0 to NORMAL2, and TANGENT is another varying although its fixed location is the next one.
MATRIX = f"""
struct Out {{ float4 p : SV_Position; float3x3 frame : NORMAL; float4 t : TANGENT; float2 uv : TEXCOORD0; }};
Out VSMain(uint i : SV_VertexID) {{
    Out o; o.p = {CORNER}; o.frame = float3x3(1, 2, 3, 4, 5, 6, 7, 8, 9); o.t = float4(10, 11, 12, 13); o.uv = 14;
    return o;
}}
float4 PSMain(Out v) : SV_Target {{ return float4(v.frame[2][1], v.frame[0][2], v.t.x, v.uv.y); }}
"""
# The elements of an array are varyings of their own to the next stage.
ELEMENTS = f"""
struct Out {{ float4 p : SV_Position; float4 n[3] : FOO; float2 uv : BAR; }};
struct In {{ float2 uv : BAR; float4 last : FOO2; float4 first : FOO0; }};
Out VSMain(uint i : SV_VertexID) {{
    Out o; o.p = {CORNER}; o.uv = float2(1, 2);
    for (uint k = 0; k < 3; k++) {{ o.n[k] = 10 * k + float4(3, 4, 5, 6); }}
    return o;
}}
float4 PSMain(In v) : SV_Target {{ return float4(v.uv.y, v.last.w, v.first.x, v.last.x); }}
"""
# Parts of matrices and arrays, written one by one, in a structure that is an output parameter.
PARTS = f"""
struct Out {{ float4 p : SV_Position; float4x2 m : FOO; float3 a[2] : BAR; }};
[shader("vertex")]
void VSMain(uint i : SV_VertexID, out Out o) {{
    o = (Out)0; o.p = {CORNER}; o.a[1] = 1;
    o.m[2][0] = 8; o.m[3].y = 9; o.a[1].x = 4; o.a[i - i + 1].z = 5;
}}
[shader("pixel")]
float4 PSMain(Out v) : SV_Target {{ return float4(v.m[2][0], v.m[3][1], v.a[1].x, v.a[1].z + v.a[1].y + v.a[0].x); }}
"""
# The varyings as parameters, matrices and arrays among them.
PARAMETERS = f"""
void VSMain(uint i : SV_VertexID, out float2 a : WORLDPOS, out float4 p : SV_Position, out float2x3 frame : FRAME,
            out float2 pair[2] : TEXCOORD, out float w : NORMAL) {{
    p = {CORNER}; a = float2(1, 2); frame[0] = 3; frame[1] = float3(4, 5, 6); frame[1].z = 7;
    pair[0] = 8; pair[1] = float2(9, 10); w = 11;
}}
float4 PSMain(float w : NORMAL, float2 pair[2] : TEXCOORD, float2x3 frame : FRAME, float2 a : WORLDPOS) : SV_Target {{
    return float4(w + a.x, pair[1].y, frame[1].z, frame[1].y);
}}
"""
# The colours are an array, and one component of the first is written alone.
COLORS = f"""
struct Colors {{ float4 c[2] : SV_Target; }};
float4 VSMain(uint i : SV_VertexID) : SV_Position {{ return {CORNER}; }}
Colors PSMain(float4 p : SV_Position) {{
    Colors o; o.c[1] = 1; o.c[0] = float4(1, 2, 3, 4); o.c[uint(p.x) / 100].y = 5; return o;
}}
"""
# The geometry shader takes the values in one order and passes them on in another, some under other semantics.
GEOMETRY = f"""
struct Out {{
    float2 a : WORLDPOS; float4 p : SV_Position; float3 n : NORMAL1; float3 frame : FRAME; nointerpolation int k : KEY;
}};
struct Taken {{ nointerpolation int k : KEY; float3 frame : FRAME; float3 n : NORMAL1; }};
struct Passed {{ float2 a : FRAME1; nointerpolation int k : KEY; float3 n : NORMAL1; float4 p : SV_Position; }};
struct In {{ float3 n : NORMAL1; float2 a : FRAME1; nointerpolation int k : KEY; }};
[shader("vertex")]
Out VSMain(uint i : SV_VertexID) {{
    Out o; o.p = 0; o.a = float2(1, 2); o.n = float3(3, 4, 5); o.frame = float3(9, 10, 11); o.k = 12;
    return o;
}}
[shader("geometry")]
[maxvertexcount(3)]
void GSMain(point Taken v[1], inout TriangleStream<Passed> s) {{
    for (uint i = 0; i < 3; i++) {{
        Passed o; o.p = {CORNER}; o.a = v[0].frame.yz; o.k = v[0].k; o.n = v[0].n; s.Append(o);
    }}
}}
[shader("pixel")]
float4 PSMain(In v) : SV_Target {{ return float4(v.a, v.n.y, v.k); }}
"""
BLOCK_VERTEX = """#version 450
layout(location = 1) out Block { flat ivec3 k; flat uvec2 pair[2]; mat2x3 m; vec4 c; } v;
void main() {
    gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1, gl_VertexIndex == 2 ? 3 : -1, 0, 1);
    v.k = ivec3(1, 2, 3); v.pair[0] = uvec2(4, 5); v.pair[1].x = 6; v.pair[1].y = 7;
    v.m = mat2x3(1); v.m[1].z = 8; v.m[0][1] = 9; v.c = vec4(10, 11, 12, 13);
}
"""
BLOCK_FRAGMENT = """#version 450
layout(location = 1) in Block { flat ivec3 k; flat uvec2 pair[2]; mat2x3 m; vec4 c; } v;
layout(location = 0) out vec4 color;
void main() { color = vec4(v.pair[1].y + v.k.z, v.m[1].z, v.m[0].y, v.c.w); }
"""
COPIED = """#include <metal_stdlib>
using namespace metal;
struct V { float4 uv; float4 pos [[position]]; };
vertex V vs(uint i [[vertex_id]]) {
    V o = {}; o.pos = float4(i % 3 == 1 ? 3 : -1, i % 3 == 2 ? 3 : -1, 0, 1); o.uv = float4(1, 2, 3, 4);
    V q = o;
    if (i > 9) { V other = {}; return other; }
    return q;
}
fragment float4 fs(V v [[stage_in]]) { return v.uv; }
"""
PROGRAMS = {
    "order": ({".hlsl": ORDER}, (10, 9, 4, 6)),
    "matrix": ({".hlsl": MATRIX}, (8, 3, 10, 14)),
    "elements": ({".hlsl": ELEMENTS}, (2, 26, 3, 23)),
    "parts": ({".hlsl": PARTS}, (8, 9, 4, 6)),
    "parts-slang": ({".slang": PARTS}, (8, 9, 4, 6)),
    "parameters": ({".hlsl": PARAMETERS}, (12, 10, 7, 5)),
    "colors": ({".hlsl": COLORS}, (1, 5, 3, 4)),
    "block": ({".vert": BLOCK_VERTEX, ".frag": BLOCK_FRAGMENT}, (10, 8, 9, 13)),
    "copied": ({".metal": COPIED}, (1, 2, 3, 4)),
}


@pytest.mark.parametrize("target", LINK_TARGETS)
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_the_fragment_shader_reads_what_the_vertex_shader_wrote(tmp_path, name, target):
    sources, expected = PROGRAMS[name]
    pixels = linked_pixels(tmp_path, sources, target)
    assert pixels == [pytest.approx(expected)] * 16


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "slang"])
@pytest.mark.parametrize("suffix", [".hlsl", ".slang"])
def test_a_geometry_shader_links_the_stages_around_it(tmp_path, suffix, target):
    pixels = linked_pixels(tmp_path, {suffix: GEOMETRY}, target)
    assert pixels == [pytest.approx((10, 11, 4, 12))] * 4


def test_draw_preserves_driver_paths_and_selected_icd(monkeypatch):
    selected = {
        "CROSSTL_CONFORMANCE_VKRUN": "/chosen/vkrun",
        "VK_DRIVER_FILES": "/chosen/lvp_icd.json",
        "VK_ICD_FILENAMES": "/chosen/lvp_icd.json",
        "VK_LAYER_PATH": "/chosen/layers",
    }
    monkeypatch.setattr(stage_link_helpers, "_vulkan_runtime", lambda: selected)
    for key in selected:
        monkeypatch.setenv(key, "unselected")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/local/libraries")
    monkeypatch.setenv("UNRELATED_WORKER_SETTING", "private")

    env = stage_link_helpers._draw_environment()
    assert env["LD_LIBRARY_PATH"] == "/local/libraries"
    assert all(env[key] == value for key, value in selected.items())
    assert "LD_LIBRARY_PATH" not in selected
    assert "UNRELATED_WORKER_SETTING" not in env
