"""Hull, domain and geometry shaders whose varyings have semantics without a GLSL location, such as ``WORLDPOS``.

See :mod:`crosstl.translator.semantics.linked_varyings`.
"""

from __future__ import annotations

import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.geometry_streams import GeometryStreamUnsupportedError
from tests.test_translator.test_stage_links import ELEMENTS

TESSELLATION = """
struct ControlPoint { float3 p : WORLDPOS; float2 uv : TEXCOORD0; float h : HEIGHT; };
struct Levels { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
struct Varyings { float4 p : SV_Position; float3 w : WORLDPOS; float2 uv : TEXCOORD0; float h : HEIGHT; };
ControlPoint VSMain(uint v : SV_VertexID) {
    ControlPoint o;
    o.p = float3(v & 1, v >> 1, 0) * 2 - 1;
    o.uv = o.p.xy;
    o.h = v;
    return o;
}
float highest(InputPatch<ControlPoint, 3> p) {
    float h = max(p[0].h, p[1].h);
    return max(h, p[2].h);
}
Levels levels(InputPatch<ControlPoint, 3> p) {
    Levels o;
    o.edges[0] = o.edges[1] = o.edges[2] = highest(p);
    o.inside = 2;
    return o;
}
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")]
[outputcontrolpoints(3)] [patchconstantfunc("levels")]
ControlPoint HSMain(InputPatch<ControlPoint, 3> p, uint i : SV_OutputControlPointID) { return p[i]; }
[domain("tri")]
Varyings DSMain(Levels c, float3 b : SV_DomainLocation, const OutputPatch<ControlPoint, 3> p) {
    Varyings o;
    float3 w = p[0].p * b.x + p[1].p * b.y + p[2].p * b.z;
    o.w = w;
    o.p = float4(w.xy, 0.5, 1);
    o.uv = p[0].uv * b.x + p[1].uv * b.y + p[2].uv * b.z;
    o.h = p[0].h * b.x + p[1].h * b.y + p[2].h * b.z;
    return o;
}
float4 PSMain(Varyings i) : SV_Target { return float4(i.uv, i.h, i.w.x); }
"""

GEOMETRY = """
struct Vertex { float4 p : SV_Position; float3 world : WORLDPOS; float2 uv : TEXCOORD0; float h : HEIGHT; };
struct Emitted { float4 p : SV_Position; float h : HEIGHT; float3 world : WORLDPOS; float2 uv : TEXCOORD0; };
struct Pixel { float4 p : SV_Position; float3 place : WORLDPOS; float2 uv : TEXCOORD0; float h : HEIGHT; };
Vertex VSMain(uint v : SV_VertexID) {
    Vertex o;
    o.p = float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0.5, 1);
    o.world = float3(0.25, 0.5, 0.75);
    o.uv = 0.125;
    o.h = 1;
    return o;
}
[maxvertexcount(3)]
void GSMain(triangle Vertex i[3], inout TriangleStream<Emitted> s) {
    for (uint k = 0; k < 3; k++) {
        Emitted o;
        float world = i[k].h;
        o.p = i[k].p;
        o.h = world * 0.5;
        o.world = i[k].world * world;
        o.uv = i[k].uv;
        s.Append(o);
    }
    s.RestartStrip();
}
float4 PSMain(Pixel i) : SV_Target { return float4(i.place.xy, i.h, i.uv.x); }
"""

STAGES = {
    "VSMain": ("vertex_shader", "vert"),
    "HSMain": ("tess_control_shader", "tesc"),
    "DSMain": ("tess_evaluation_shader", "tese"),
    "GSMain": ("geometry_shader", "geom"),
    "PSMain": ("fragment_shader", "frag"),
}


def _translate(tmp_path, source, entries):
    path = tmp_path / "stages.hlsl"
    path.write_text(source, encoding="utf-8")
    return {
        entry: crosstl.translate(
            str(path), backend="opengl", entry_point=entry, format_output=False
        )
        for entry in entries
    }


def _link(tmp_path, shaders):
    """Link the shaders as OpenGL does, and as an OpenGL SPIR-V module does, by location."""
    if shutil.which("glslangValidator") is None:
        return
    files = []
    for entry, code in shaders.items():
        files.append(str(tmp_path / f"{entry}.{STAGES[entry][1]}"))
        (tmp_path / files[-1]).write_text(code, encoding="utf-8")
    for arguments in (["-l"], ["-G", "-l", "-o", str(tmp_path / "linked.spv")]):
        result = subprocess.run(
            ["glslangValidator", *arguments, *files], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout


def _draw(shaders, pixel):
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(backend="egl")
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {error}")
    try:
        if context.version_code < 440:
            pytest.skip("the driver's OpenGL is older than the output's")
        program = context.program(
            **{STAGES[entry][0]: code for entry, code in shaders.items()}
        )
        target = context.framebuffer([context.texture((8, 8), 4, dtype="f4")])
        target.use()
        mode = moderngl.TRIANGLES
        if "HSMain" in shaders:
            mode, context.patch_vertices = moderngl.PATCHES, 3
        context.vertex_array(program, []).render(mode, vertices=3)
        x, y = pixel
        return struct.unpack_from(
            "<4f", target.read(components=4, dtype="f4"), 16 * (8 * y + x)
        )
    finally:
        context.release()


def test_a_hull_and_a_domain_shader_link_by_the_names_of_the_members(tmp_path):
    shaders = _translate(
        tmp_path, TESSELLATION, ["VSMain", "HSMain", "DSMain", "PSMain"]
    )
    assert "in vec3 p[];" in shaders["HSMain"]
    # ``WORLDPOS`` is called ``p`` before the domain stage and ``w`` after it, so its location links it.
    assert "layout(location = 0) out vec3 te_out_w;" in shaders["DSMain"]
    assert "layout(location = 0) in vec3 w;" in shaders["PSMain"]
    _link(tmp_path, shaders)
    values = _draw(shaders, (1, 1))
    assert values == pytest.approx((-0.625, -0.625, 0.5625, -0.625))


def test_a_geometry_shader_and_its_neighbours_agree_on_locations(tmp_path):
    shaders = _translate(tmp_path, GEOMETRY, ["VSMain", "GSMain", "PSMain"])
    assert "layout(location = 0) in vec3 in_world[3];" in shaders["GSMain"]
    assert "layout(location = 0) out vec3 out_world;" in shaders["GSMain"]
    assert "layout(location = 0) in vec3 place;" in shaders["PSMain"]
    _link(tmp_path, shaders)
    assert _draw(shaders, (4, 4)) == pytest.approx((0.25, 0.5, 0.5, 0.125))


def test_a_geometry_shader_alone_links_distinct_names(tmp_path):
    source = GEOMETRY[: GEOMETRY.index("Vertex VSMain")]
    source += GEOMETRY[GEOMETRY.index("[maxvertexcount") : GEOMETRY.index("float4 PS")]
    with pytest.raises(GeometryStreamUnsupportedError, match="of the same name"):
        _translate(tmp_path, source, ["GSMain"])
    source = source.replace(
        "float h : HEIGHT; float3 world", "float e : HEIGHT; float3 w"
    )
    source = source.replace("o.h", "o.e").replace("o.world", "o.w")
    shader = _translate(tmp_path, source, ["GSMain"])["GSMain"]
    assert "CROSSGL_LOCATION(0) in vec3 world[3];" in shader
    assert "CROSSGL_LOCATION(1) out vec3 w;" in shader
    # The local of the same name no longer hides the input.
    assert "float world_1 = h[k];" in shader


def test_the_elements_of_an_array_link_one_by_one(tmp_path):
    """OpenGL links variables of one type only: ``out vec4 n[3]`` does not reach ``in vec4 last``."""
    shaders = _translate(tmp_path, ELEMENTS, ["VSMain", "PSMain"])
    assert "out vec4 n_2;" in shaders["VSMain"]
    _link(tmp_path, shaders)
    assert _draw(shaders, (4, 4)) == (2, 26, 3, 23)


# Each stage has a structure of its own, in another order, and none of the semantics has a fixed location.
REORDERED = """
struct V { float4 junk : JUNK; float3 p : WORLDPOS; float3 m : FRAME; float h : NORMAL1; };
struct Taken { float h : NORMAL1; float3 p : WORLDPOS; float3 tint : FRAME; };
struct Control { float2 uv : UVS; float3 p : WORLDPOS; float h : NORMAL1; };
struct Read { float h : NORMAL1; float3 p : WORLDPOS; float2 uv : UVS; };
struct Levels { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; float3 tint : TINT; };
struct D { float h : NORMAL1; float4 p : SV_Position; float3 w : WORLDPOS; float2 uv : UVS; float3 tint : TINT; };
struct P { float3 tint : TINT; float2 uv : UVS; float h : NORMAL1; };
V VSMain(uint v : SV_VertexID) {
    V o;
    o.junk = 99;
    o.p = float3(v & 1, v >> 1, 0) * 2 - 1;
    o.m = float3(4, 5, 6);
    o.h = 7;
    return o;
}
Levels levels(InputPatch<Taken, 3> p) {
    Levels o;
    o.edges[0] = o.edges[1] = o.edges[2] = 2;
    o.inside = 2;
    o.tint = p[0].tint;
    return o;
}
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")]
[outputcontrolpoints(3)] [patchconstantfunc("levels")]
Control HSMain(InputPatch<Taken, 3> p, uint i : SV_OutputControlPointID) {
    Control o;
    o.p = p[i].p;
    o.h = p[i].h;
    o.uv = p[i].tint.xy * 2;
    return o;
}
[domain("tri")]
D DSMain(Levels c, float3 b : SV_DomainLocation, const OutputPatch<Read, 3> p) {
    D o;
    o.w = p[0].p * b.x + p[1].p * b.y + p[2].p * b.z;
    o.p = float4(o.w.xy, 0.5, 1);
    o.uv = p[0].uv;
    o.h = p[1].h;
    o.tint = c.tint;
    return o;
}
float4 PSMain(P i) : SV_Target { return float4(i.uv.y, i.h, i.tint.xz); }
"""


def test_tessellation_stages_link_structures_in_any_order(tmp_path):
    entries = ["VSMain", "HSMain", "DSMain", "PSMain"]
    shaders = _translate(tmp_path, REORDERED, entries)
    _link(tmp_path, shaders)
    assert _draw(shaders, (1, 1)) == (10, 7, 4, 6)
