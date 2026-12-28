"""A GLSL source with several stages compiles stage by stage with the macros that glslang itself defines."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.project.pipeline import (
    _filter_glslang_guarded_stage_source,
    _glslang_guarded_stages,
)

PROGRAM = """
struct Point { float4 p : SV_Position; float h : HEIGHT; };
struct Patch { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
float raised(float h) { return h * 2 + 1; }
Point VSMain(float3 p : POSITION) { Point o; o.p = float4(p, 1); o.h = p.z; return o; }
Patch HSPatch(InputPatch<Point, 3> v) {
    Patch o; o.edges[0] = o.edges[1] = o.edges[2] = 4; o.inside = raised(v[0].h); return o;
}
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")] [outputcontrolpoints(3)]
[patchconstantfunc("HSPatch")]
Point HSMain(InputPatch<Point, 3> v, uint i : SV_OutputControlPointID) { return v[i]; }
[domain("tri")]
Point DSMain(Patch f, float3 at : SV_DomainLocation, const OutputPatch<Point, 3> v) {
    Point o; o.p = v[0].p * at.x + v[1].p * at.y + v[2].p * at.z; o.h = raised(v[0].h); return o;
}
float4 PSMain(Point i) : SV_Target { return i.h; }
"""
RAYS = """
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> image : register(u0);
struct Payload { float4 color; };
[shader("raygeneration")] void Rays() {
    RayDesc ray; ray.Origin = 0; ray.Direction = float3(0, 0, 1); ray.TMin = 0; ray.TMax = 1;
    Payload p; p.color = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, p);
    image[DispatchRaysIndex().xy] = p.color;
}
[shader("miss")] void Sky(inout Payload p) { p.color = 1; }
"""
MESH = """
struct Sent { uint count; };
struct Corner { float4 p : SV_Position; float h : HEIGHT; };
groupshared Sent sent;
[numthreads(1, 1, 1)] void ASMain() { sent.count = 1; DispatchMesh(1, 1, 1, sent); }
[outputtopology("triangle")] [numthreads(1, 1, 1)]
void MSMain(in payload Sent s, out vertices Corner v[3], out indices uint3 t[1]) {
    SetMeshOutputCounts(3, s.count);
    for (uint i = 0; i < 3; i++) { v[i].p = float4(i, i, 0, 1); v[i].h = s.count; }
    t[0] = uint3(0, 1, 2);
}
float4 PSMain(Corner c) : SV_Target { return c.h; }
"""
_VULKAN = ["--target-env", "vulkan1.2"]


@pytest.mark.parametrize(
    ("source", "stages", "options"),
    [
        (PROGRAM, ["vert", "tesc", "tese", "frag"], []),
        (RAYS, ["rgen", "rmiss"], _VULKAN),
        (MESH, ["task", "mesh", "frag"], _VULKAN),
    ],
    ids=["tessellation", "rays", "mesh"],
)
def test_glslang_finds_every_stage_without_macros_from_the_host(
    tmp_path, source, stages, options
):
    path = tmp_path / "program.hlsl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    output = tmp_path / "program.glsl"
    output.write_text(code)
    assert sorted(_glslang_guarded_stages(output)) == sorted(stages)
    if shutil.which("glslangValidator") is None:
        pytest.skip("needs glslangValidator")
    for stage in stages:
        command = ["glslangValidator", *options, "-S", stage, str(output)]
        if options:
            command += ["-o", str(tmp_path / "stage.spv")]
        else:
            command += ["-l"]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, stage + result.stdout + code


def test_a_stage_keeps_the_code_it_shares_and_conditions_that_are_no_guards():
    source = """#ifdef GL_VERTEX_SHADER
#if LEVEL > 1
int a;
#endif
int b;
#endif
#if defined(GL_TESS_CONTROL_SHADER) || defined(GL_TESSELLATION_CONTROL_SHADER) || defined(GL_FRAGMENT_SHADER)
int c;
#endif
#ifdef GL_EXT_mesh_shader
int d;
#endif
"""

    def names(macro):
        text = _filter_glslang_guarded_stage_source(source, macro)
        return re.findall(r"#\w+|int (\w)", text), text.count("#")

    assert names("GL_VERTEX_SHADER") == (["", "a", "", "b", "", "d", ""], 4)
    assert names("GL_TESS_CONTROL_SHADER") == (["c", "", "d", ""], 2)
    assert names("GL_FRAGMENT_SHADER") == (["c", "", "d", ""], 2)
    assert names("GL_COMPUTE_SHADER") == (["", "d", ""], 2)
