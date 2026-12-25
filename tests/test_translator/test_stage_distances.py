"""Clip and cull distances in every stage that has them, written to one array of GLSL and SPIR-V."""

import re
import shutil
import subprocess

import pytest

from crosstl import translate
from tests.test_translator.test_tessellation_patches import _glslang, _spirv_val

HULL_AND_DOMAIN = """struct CP { float4 p : SV_Position; float2 uv : TEXCOORD0; float2 clip : SV_ClipDistance1; float c0 : SV_ClipDistance0; float cu : SV_CullDistance; };
struct HC { float e[3] : SV_TessFactor; float i : SV_InsideTessFactor; };
struct DO { float4 p : SV_Position; float3 n : COLOR; float2 clip : SV_ClipDistance1; float c0 : SV_ClipDistance0; float cu : SV_CullDistance; uint l : SV_RenderTargetArrayIndex; };
HC pc(InputPatch<CP, 3> ip, OutputPatch<CP, 3> op) { HC o; o.e[0] = o.e[1] = o.e[2] = 3 + ip[0].c0 + op[1].clip.y; o.i = 3; return o; }
[domain("tri")][partitioning("integer")][outputtopology("triangle_cw")][outputcontrolpoints(3)][patchconstantfunc("pc")]
CP HS(InputPatch<CP, 3> ip, uint i : SV_OutputControlPointID) { CP c = ip[i]; c.cu += 1; return c; }
[domain("tri")] DO DS(HC h, float3 b : SV_DomainLocation, const OutputPatch<CP, 3> t) { DO o; o.p = t[0].p * b.x + t[1].p * b.y + t[2].p * b.z; o.n = b; o.clip = t[0].clip * b.x + t[1].clip * b.y; o.c0 = t[2].c0; o.cu = t[0].cu; o.l = 1; return o; }
"""

GEOMETRY = """struct V { float4 p : SV_Position; float3 n : COLOR; float2 clip : SV_ClipDistance1; float c0 : SV_ClipDistance0; float cu : SV_CullDistance; };
struct GO { float4 p : SV_Position; float3 c : TEXCOORD0; float2 clip : SV_ClipDistance; uint rt : SV_RenderTargetArrayIndex; };
[maxvertexcount(6)] void main(triangle V i[3], inout TriangleStream<GO> os, uint pid : SV_PrimitiveID) { for (uint l = 0; l < 2; l++) { for (int k = 0; k < 3; k++) { GO g; g.p = i[k].p; g.c = i[k].n * pid; g.clip = i[k].clip + i[k].c0 + i[k].cu; g.rt = l; os.Append(g); } os.RestartStrip(); } }
"""

REDECLARED_VERTEX = """#version 450
layout(location=0) in vec3 p;
out float gl_ClipDistance[2];
void main() { gl_Position = vec4(p, 1); gl_ClipDistance[0] = p.x; gl_ClipDistance[1] = 2.0; }
"""

REDECLARED_BLOCK = """#version 450
layout(location=0) in vec3 p;
out gl_PerVertex { vec4 gl_Position; float gl_PointSize; float gl_ClipDistance[3]; float gl_CullDistance[1]; };
void main() { gl_Position = vec4(p, 1); gl_PointSize = 1.0; for (int i = 0; i < 3; i++) gl_ClipDistance[i] = p[i]; gl_CullDistance[0] = 1.0; }
"""

REDECLARED_FRAGMENT = """#version 450
in float gl_ClipDistance[2];
layout(location=0) out vec4 o;
void main() { o = vec4(gl_ClipDistance[0], gl_ClipDistance[1], 0, 1); }
"""

REDECLARED_EVALUATION = """#version 450
layout(triangles, equal_spacing, cw) in;
out float gl_ClipDistance[2];
out float gl_CullDistance[1];
void main() { gl_Position = gl_in[0].gl_Position; gl_ClipDistance[0] = 1.0; gl_ClipDistance[1] = 2.0; gl_CullDistance[0] = 1.0; }
"""

GEOMETRY_BLOCKS = """#version 450
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
in gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[2]; } gl_in[];
out gl_PerVertex { vec4 gl_Position; float gl_PointSize; float gl_ClipDistance[2]; };
void main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; for (int k = 0; k < 2; k++) gl_ClipDistance[k] = gl_in[i].gl_ClipDistance[k]; EmitVertex(); } EndPrimitive(); }
"""


def _translate(tmp_path, source, name, backend, **options):
    path = tmp_path / name
    path.write_text(source)
    return translate(str(path), backend=backend, format_output=False, **options)


def test_tessellation_structures_pack_distances_by_their_number(tmp_path):
    spirv = _translate(tmp_path, HULL_AND_DOMAIN, "a.hlsl", "vulkan")
    _spirv_val(tmp_path, spirv)
    assert spirv.count("BuiltIn ClipDistance") == 3
    assert spirv.count("BuiltIn CullDistance") == 3

    hull = _translate(tmp_path, HULL_AND_DOMAIN, "a.hlsl", "opengl", entry_point="HS")
    assert "gl_out[gl_InvocationID].gl_ClipDistance[0] = hs_point.c0;" in hull
    assert "gl_out[gl_InvocationID].gl_ClipDistance[2] = hs_point.clip.y;" in hull
    _glslang(tmp_path, hull, "tesc")


def test_a_domain_stage_writes_the_layer(tmp_path):
    glsl = _translate(tmp_path, HULL_AND_DOMAIN, "a.hlsl", "opengl")

    assert "gl_ClipDistance[1] = ds_vertex.clip.x;" in glsl
    assert "gl_Layer = int(ds_vertex.l);" in glsl


def test_geometry_structures_hold_distances(tmp_path):
    glsl = _translate(tmp_path, GEOMETRY, "a.geom.hlsl", "opengl")
    assert "gl_ClipDistance[1] = g.clip.y;" in glsl
    _glslang(tmp_path, glsl, "geom")
    _spirv_val(tmp_path, _translate(tmp_path, GEOMETRY, "a.geom.hlsl", "vulkan"))


@pytest.mark.parametrize(
    ("source", "name"),
    [
        (REDECLARED_VERTEX, "a.vert"),
        (REDECLARED_BLOCK, "a.vert"),
        (REDECLARED_FRAGMENT, "a.frag"),
        (REDECLARED_EVALUATION, "a.tese"),
        (GEOMETRY_BLOCKS, "a.geom"),
    ],
)
def test_a_declared_size_keeps_the_built_in(tmp_path, source, name):
    spirv = _translate(tmp_path, source, name, "vulkan")
    assert "BuiltIn ClipDistance" in spirv
    _spirv_val(tmp_path, spirv)

    glsl = _translate(tmp_path, source, name, "opengl")
    assert "crossgl_gl_" not in glsl
    _glslang(tmp_path, glsl, name.split(".")[1])


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_hlsl_names_the_system_value_of_a_redeclared_array(tmp_path, target):
    code = _translate(tmp_path, REDECLARED_VERTEX, "a.vert", target)

    assert re.search(r"gl_ClipDistance\[2\]\s*: SV_ClipDistance", code)


def test_an_unnumbered_semantic_links_by_name_in_glsl(tmp_path):
    source = HULL_AND_DOMAIN.replace("uv : TEXCOORD0", "uv : MYCOORD")
    hull = _translate(tmp_path, source, "a.hlsl", "opengl", entry_point="HS")

    assert "in vec2 uv[];" in hull


CONTROL = """#version 450
layout(vertices = 3) out;
layout(location=0) in vec2 uv[];
layout(location=0) out vec2 ouv[];
void main() { gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position; ouv[gl_InvocationID] = uv[gl_InvocationID]; gl_out[gl_InvocationID].gl_ClipDistance[0] = gl_in[gl_InvocationID].gl_ClipDistance[1]; gl_out[gl_InvocationID].gl_ClipDistance[1] = 2.0; gl_out[gl_InvocationID].gl_PointSize = gl_in[gl_InvocationID].gl_PointSize;
 gl_TessLevelOuter[0] = 1; gl_TessLevelOuter[1] = 1; gl_TessLevelOuter[2] = 1; gl_TessLevelInner[0] = 1; }
"""

EVALUATION = """#version 450
#extension GL_ARB_shader_viewport_layer_array : require
layout(triangles, equal_spacing, cw) in;
layout(location=0) in vec2 uv[];
layout(location=0) out vec2 ouv;
void main() { gl_Position = gl_in[0].gl_Position + gl_in[1].gl_ClipDistance[0] + gl_in[2].gl_Position; gl_PointSize = 2.0; ouv = uv[0]; gl_ClipDistance[1] = 1.0; gl_ClipDistance[0] = gl_TessCoord.x; gl_Layer = 1; }
"""

GEOMETRY_POINT_SIZE = GEOMETRY_BLOCKS.replace(
    "EmitVertex", "gl_PointSize = gl_in[i].gl_PointSize; EmitVertex"
)


def _run(tmp_path, tool, *arguments):
    if shutil.which(tool):
        command = [tool, *arguments]
        done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
        assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize(
    ("source", "name", "profile", "stage"),
    [
        (CONTROL, "a.tesc", "hs_6_6", "hull"),
        (EVALUATION, "a.tese", "ds_6_6", "domain"),
        (GEOMETRY_POINT_SIZE, "a.geom", "gs_6_6", "geometry"),
    ],
)
def test_glsl_stages_name_their_built_ins_in_hlsl_and_slang(
    tmp_path, source, name, profile, stage
):
    hlsl = _translate(tmp_path, source, name, "directx")
    assert "SV_ClipDistance" in hlsl
    (tmp_path / "out.hlsl").write_text(hlsl)
    entry = re.search(r"\b[A-Z]SMain\b", hlsl).group()
    _run(tmp_path, "dxc", "-T", profile, "-E", entry, "out.hlsl")

    if stage != "geometry":
        # Slang's hull and domain stages have no point size.
        with pytest.raises(Exception, match="gl_PointSize"):
            _translate(tmp_path, source, name, "slang")
        source = re.sub(
            r"gl_out\S+gl_PointSize = [^;]*;|gl_PointSize = 2.0;", "", source
        )
    slang = _translate(tmp_path, source, name, "slang")
    assert "SV_ClipDistance" in slang
    (tmp_path / "out.slang").write_text(slang)
    arguments = ["-target", "spirv", "-entry", "main", "-stage", stage]
    _run(tmp_path, "slangc", "out.slang", *arguments, "-o", "out.spv")
