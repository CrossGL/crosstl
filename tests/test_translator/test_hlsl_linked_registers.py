"""Direct3D 12 needs an input in the register that the stage before writes, and DXC numbers them in declaration order.

See :mod:`crosstl.translator.codegen.hlsl_linked_registers`.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_linked_registers import link_registers

METAL = "#include <metal_stdlib>\nusing namespace metal;\n"
MEMBERS = METAL + """
struct Out {
    float4 p [[position]]; float2 uv; float3 n; int k; float4 c[2]; float3x3 m; float a; float w; float last;
};
struct In { float w; float a; float3x3 m; };
struct Flat { int k [[flat]]; float2 uv; };
vertex Out vs(uint i [[vertex_id]]) {
    Out o; o.p = float4(i); o.uv = 1; o.n = 2; o.k = 3; o.c[0] = o.c[1] = 4; o.m = float3x3(5); o.a = o.w = o.last = 6;
    return o;
}
fragment float4 fs(In in [[stage_in]]) { return float4(in.m[1], in.w + in.a); }
fragment float4 fl(bool f [[front_facing]], Flat in [[stage_in]]) { return float4(in.k, in.uv, f); }
fragment float4 every(Out in [[stage_in]]) { return in.c[1]; }
"""
INTERPOLATION = METAL + """
struct Out { float4 p [[position]]; float a; float b; float c; float d; float cut [[clip_distance]]; int k [[flat]]; float e; };
struct In {
    float e; float a [[center_no_perspective]]; float b [[centroid_perspective]]; float d [[sample_no_perspective]];
    int k [[flat]];
};
vertex Out vs(uint i [[vertex_id]]) {
    Out o; o.p = float4(i); o.a = o.b = o.c = o.d = o.e = 1; o.cut = 1; o.k = 2; return o;
}
fragment float4 fs(In in [[stage_in]]) { return float4(in.a + in.b, in.d, in.k, in.e); }
"""
PATCHES = METAL + """
struct Point { float3 pos [[attribute(0)]]; };
struct Patch { patch_control_point<Point> points; };
struct Out { float4 p [[position]]; float2 uv; float3 n; };
struct In { float3 n; };
[[patch(triangle, 3)]] vertex Out ds(Patch t [[stage_in]], float3 b [[position_in_patch]]) {
    Out o; o.p = float4(t.points[0].pos * b.x + t.points[1].pos * b.y + t.points[2].pos * b.z, 1);
    o.uv = b.xy; o.n = b; return o;
}
fragment float4 fs(In in [[stage_in]], bool f [[front_facing]]) { return f ? float4(in.n, 1) : float4(0); }
"""
LOOSE = """
struct VOut { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) n: vec3<f32>, @location(2) c: vec4<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var o: VOut; o.p = vec4<f32>(f32(i)); o.uv = vec2<f32>(1.0); o.n = vec3<f32>(1.0); o.c = vec4<f32>(1.0); return o;
}
@fragment fn fs(@builtin(front_facing) f: bool, @location(2) p: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = p * 2.0;
    return select(uv, -p, f);
}
"""
OUTPUTS = """
void VSMain(uint i : SV_VertexID, out nointerpolation uint2 k : COLOR, out float4 p : SV_Position, out noperspective float2 uv : TEXCOORD0,
            out float3 n : NORMAL) { k = 1; p = float4(i, 0, 0, 1); uv = 2; n = 3; }
float4 PSMain(float3 n : NORMAL) : SV_Target { return n.xyzx; }
"""
# The members of ``In`` lie on both sides of ``m``, so they become parameters.
MIXED = """
struct Out { float4 p : SV_Position; float2 uv : TEXCOORD0; float4 a[2] : COLOR0; float3 m : NORMAL; nointerpolation float b : COLOR2; };
struct In { nointerpolation float b : COLOR2; float4 a[2] : COLOR0; };
Out VSMain(uint i : SV_VertexID) { return (Out)0; }
float4 PSMain(float3 m : NORMAL, In v, bool f : SV_IsFrontFace) : SV_Target { return f ? v.a[1] * v.b : m.xyzx; }
"""
GEOMETRY = """
struct VOut { float4 p : SV_Position; float2 uv : TEXCOORD0; float3 n : NORMAL; };
struct GIn { float3 n : NORMAL; float4 p : SV_Position; };
struct GOut { float4 p : SV_Position; float3 n : NORMAL; float h : TEXCOORD1; uint layer : SV_RenderTargetArrayIndex; };
VOut VSMain(uint i : SV_VertexID) {
    VOut o; o.p = float4(i, 0, 0, 1); o.uv = float2(1, 2); o.n = float3(1, 2, 3); return o;
}
[maxvertexcount(3)]
void GSMain(triangle GIn v[3], inout TriangleStream<GOut> s) {
    for (int i = 0; i < 3; i++) { GOut o; o.p = v[i].p; o.n = v[i].n; o.h = i; o.layer = 1; s.Append(o); }
}
float4 PSMain(float h : TEXCOORD1, bool f : SV_IsFrontFace) : SV_Target { return f ? h : 0; }
"""
TESSELLATION = """
struct VOut { float4 p : SV_Position; float2 uv : TEXCOORD0; float3 n : NORMAL; };
struct HIn { float3 n : NORMAL; float4 p : SV_Position; };
struct HOut { float3 n : NORMAL; float2 k : TEXCOORD3; float4 p : SV_Position; };
struct Factors { float e[3] : SV_TessFactor; float i : SV_InsideTessFactor; };
struct DOut { float4 p : SV_Position; float3 n : NORMAL; float2 q : TEXCOORD4; };
VOut VSMain(uint i : SV_VertexID) {
    VOut o; o.p = float4(i, 0, 0, 1); o.uv = float2(1, 2); o.n = float3(1, 2, 3); return o;
}
Factors PatchMain(InputPatch<HIn, 3> v) { Factors c; c.e[0] = c.e[1] = c.e[2] = v[0].n.x; c.i = 1; return c; }
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")] [outputcontrolpoints(3)]
[patchconstantfunc("PatchMain")]
HOut HSMain(InputPatch<HIn, 3> v, uint i : SV_OutputControlPointID) {
    HOut o; o.n = v[i].n; o.k = 1; o.p = v[i].p; return o;
}
[domain("tri")]
DOut DSMain(Factors c, float3 b : SV_DomainLocation, const OutputPatch<HOut, 3> v) {
    DOut o; o.p = v[0].p * b.x; o.n = v[1].n * b.y; o.q = c.i; return o;
}
float4 PSMain(float2 q : TEXCOORD4) : SV_Target { return q.xyxy; }
"""
PROGRAMS = {
    "members": (
        MEMBERS,
        "metal",
        {"VSMain": (("PSMain", 11), ("PSMain_2", 5), ("PSMain_3", 12))},
    ),
    "interpolation": (INTERPOLATION, "metal", {"VSMain": (("PSMain", 8),)}),
    "patches": (PATCHES, "metal", {"DSMain": (("PSMain", 4),)}),
    "loose": (LOOSE, "wgsl", {"VSMain": (("PSMain", 5),)}),
    "outputs": (OUTPUTS, "hlsl", {"VSMain": (("PSMain", 4),)}),
    "mixed": (MIXED, "hlsl", {"VSMain": (("PSMain", 7),)}),
    "geometry": (
        GEOMETRY,
        "hlsl",
        {"VSMain": (("GSMain", 3),), "GSMain": (("PSMain", 4),)},
    ),
    "tessellation": (
        TESSELLATION,
        "hlsl",
        {
            "VSMain": (("HSMain", 3),),
            "HSMain": (("DSMain", 3),),
            "DSMain": (("PSMain", 3),),
        },
    ),
}


def _hlsl(tmp_path, source, language):
    path = tmp_path / f"shader.{language}"
    path.write_text(source)
    return crosstl.translate(str(path), "directx", format_output=False)


def _registers(tmp_path, code, entry, which):
    """Semantic -> (components, register) of the signature that DXC gives ``entry``."""
    path = tmp_path / "out.hlsl"
    path.write_text(code)
    profile = f"{entry[:2].lower()}_6_2"
    listing = subprocess.run(
        ["dxc", "-T", profile, "-E", entry, "-Wno-ignored-attributes", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    table = listing.split(f"; {which} signature:")[1].split("signature:")[0]
    rows = re.findall(r"^; (\w+) +(\d+) +([xyzw][xyzw ]*?) +(\d+) ", table, re.M)
    return {(name.upper(), index): (mask, row) for name, index, mask, row in rows}


@pytest.mark.skipif(shutil.which("dxc") is None, reason="needs dxc")
@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_every_input_has_the_register_of_its_output(tmp_path, program):
    source, language, links = PROGRAMS[program]
    code = _hlsl(tmp_path, source, language)
    for writer, readers in links.items():
        written = _registers(tmp_path, code, writer, "Output")
        for reader, count in readers:
            read = _registers(tmp_path, code, reader, "Input")
            assert len(read) == count
            linked = {key: read[key] for key in read.keys() & written.keys()}
            assert len(linked) >= count - 1
            assert linked == {key: written[key] for key in linked}


def test_loose_inputs_follow_the_order_of_the_outputs(tmp_path):
    code = _hlsl(tmp_path, LOOSE, "wgsl")
    declared = re.sub(r"\s*:\s*", ": ", re.search(r"PSMain\((.*)\):", code)[1])
    # ``p`` and ``uv`` are taken, so the values that the shader does not read have other names.
    assert declared == (
        "float4 p_: SV_POSITION, float2 uv_: TEXCOORD0, float3 n: TEXCOORD1, float4 p: TEXCOORD2, "
        "bool f: SV_IsFrontFace"
    )


VERTEX = """struct VOut {
    float4 p: SV_POSITION;
    float2 uv: TEXCOORD0;
    float4 c: TEXCOORD1;
};
VOut VSMain(uint i : SV_VertexID) {
    return (VOut)0;
}
"""
PIXEL = """struct PIn {
    float4 c: TEXCOORD1;
};
float4 PSMain(PIn v): SV_TARGET {
    return v.c;
}
"""


def test_structures_take_the_unread_outputs():
    assert (
        "struct PIn {\n    float4 p: SV_POSITION;\n    float2 uv: TEXCOORD0;\n    float4 c: TEXCOORD1;\n};"
        in (link_registers(VERTEX + PIXEL))
    )


def test_a_structure_that_has_to_stay_is_filled_from_parameters():
    pixel = PIXEL.replace("return v.c;", "PIn w = {v.c};\n    return w.c;")
    assert link_registers(VERTEX + pixel) == VERTEX + pixel.replace(
        "PIn v): SV_TARGET {\n",
        "float4 p: SV_POSITION, float2 uv: TEXCOORD0, float4 v_c: TEXCOORD1): SV_TARGET {\n"
        "    PIn v;\n    v.c = v_c;\n",
    )


@pytest.mark.parametrize(
    "code",
    [
        # Declared alike up to the last one that the shader reads.
        VERTEX
        + PIXEL.replace("    float4 c: TEXCOORD1;", "    float4 q: SV_POSITION;"),
        VERTEX
        + "float4 PSMain(VOut v, bool f : SV_IsFrontFace): SV_TARGET {\n    return v.c;\n}\n",
        # No stage of the file writes it.
        VERTEX + PIXEL.replace("TEXCOORD1", "TEXCOORD5"),
        PIXEL,
        # Two vertex shaders write it to different registers.
        VERTEX
        + PIXEL
        + VERTEX.replace("VOut", "Other")
        .replace("VSMain", "VSMain_2")
        .replace("    float2 uv: TEXCOORD0;\n", ""),
        # Another type takes other components.
        VERTEX + PIXEL.replace("float4 c", "float3 c"),
        # The members are given in their order, and only an input itself has a value for another sample.
        VERTEX
        + PIXEL.replace(
            "return v.c;",
            "PIn w = {v.c};\n    return w.c + EvaluateAttributeCentroid(v.c);",
        ),
    ],
)
def test_what_links_or_cannot_be_told_stays(code):
    assert link_registers(code) == code
