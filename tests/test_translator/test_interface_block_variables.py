"""GLSL interface blocks of geometry and tessellation stages, in HLSL and Slang output.

HLSL has no interface blocks, and output refused a geometry or tessellation stage that used one. The members are now
stage variables at the locations GLSL gives them. A local that hides a stage variable, and overloads of a function
that uses one, are also translated.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

GEOMETRY = """#version 460
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) in VertexData {
    vec2 uv;
    mat3 frame;
    flat uint id;
} vertex_in[3];
layout(location = 2) out VertexData {
    vec2 uv;
    layout(location = 7) vec3 normal;
    flat uint id;
} vertex_out;
layout(location = 0) out vec4 color;
float shade(float x) { return x * vertex_in[0].uv.x; }
float shade(vec2 x) { vec4 color = x.xyxy; return color.x + shade(color.y); }
void main() {
    for (int i = 0; i < vertex_in.length(); ++i) {
        vec3 normal = vertex_in[i].frame[2];
        gl_Position = gl_in[i].gl_Position;
        vertex_out.uv = vertex_in[i].uv;
        vertex_out.normal = normal;
        vertex_out.id = vertex_in[i].id;
        color = vec4(shade(vertex_in[i].uv));
        EmitVertex();
    }
}
"""

CONTROL = """#version 460
layout(vertices = 3) out;
in Data { layout(location = 1) vec3 normal; vec2 uv; } vin[];
layout(location = 0) out Data { vec3 normal; vec2 uv; } vout[];
layout(location = 4) patch out Patch { vec4 tint; float weights[2]; vec2 last; };
void put() {
    vout[gl_InvocationID].normal = vin[gl_InvocationID].normal;
    vout[gl_InvocationID].uv = vin[0].uv;
}
void main() {
    put();
    tint = vec4(1.0);
    weights[1] = 2.0;
    weights[0] = 1.0;
    last = vec2(3.0);
    gl_TessLevelOuter[0] = 1.0;
    gl_TessLevelOuter[1] = 1.0;
    gl_TessLevelOuter[2] = 1.0;
    gl_TessLevelInner[0] = 1.0;
}
"""


def _translate(tmp_path, source, suffix, backend="directx"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


@pytest.mark.parametrize("backend", ["directx", "slang"])
def test_geometry_block_members_keep_their_locations(tmp_path, backend):
    code = _translate(tmp_path, GEOMETRY, "geom", backend)
    for member, location in [
        ("vertex_in_uv", 0),
        ("vertex_in_frame", 1),
        ("vertex_in_id", 4),
        ("vertex_out_uv", 2),
        ("vertex_out_normal", 7),
        ("vertex_out_id", 8),
        ("color", 0),
    ]:
        assert re.search(rf"\b{member} ?: TEXCOORD{location};", code), member
    assert re.search(r"nointerpolation \w+ vertex_out_id", code)


def test_patch_block_members_keep_their_locations(tmp_path):
    code = _translate(tmp_path, CONTROL, "tesc")
    for member, location in (
        ("float3 vin_normal", 1),
        ("float2 vin_uv", 2),
        ("float2 vout_uv", 1),
        ("float4 tint", 4),
        ("float weights[2]", 5),
        ("float2 last", 7),
    ):
        # clang-format, when installed, puts a space before the colon.
        pattern = rf"{re.escape(member)} ?: TEXCOORD{location};"
        assert re.search(pattern, code), member


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not installed")
@pytest.mark.parametrize(
    "source, suffix, profile, entry",
    [
        (GEOMETRY, "geom", "gs_6_0", "GSMain"),
        (CONTROL, "tesc", "hs_6_0", "HSMain"),
    ],
    ids=["geometry", "control"],
)
def test_dxc_compiles_the_blocks(tmp_path, source, suffix, profile, entry):
    path = tmp_path / "shader.hlsl"
    path.write_text(_translate(tmp_path, source, suffix))
    result = subprocess.run(
        ["dxc", "-T", profile, "-E", entry, str(path)]
        + ["-Fo", str(tmp_path / "shader.bin")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
