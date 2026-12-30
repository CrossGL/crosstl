"""Pixel shader inputs read at each vertex of the triangle, in HLSL output.

GLSL's ``pervertexEXT`` inputs were refused, and ``GetAttributeAtVertex`` with a variable index reached DXC, which
takes only a literal ("VertexID must be constant").
"""

import re
import shutil
import subprocess

import pytest

import crosstl

GLSL = """#version 460
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) pervertexEXT in vec3 colour[3];
layout(location = 1) pervertexEXT in float weight[];
layout(location = 2) pervertexEXT flat in int kind[];
layout(location = 0) out vec4 result;
void main() {
    vec3 total = vec3(0.0);
    for (int i = 0; i < 3; ++i) total += colour[i] * gl_BaryCoordEXT[i] * weight[i];
    result = vec4(total + colour[2].zyx, float(kind[1] + kind[kind[0] & 1]));
}
"""
SLANG = """StructuredBuffer<uint> vertices;
[shader("fragment")]
float4 main(nointerpolation float2 uv : TEXCOORD, uint id : SV_PrimitiveID) : SV_Target {
    return float4(GetAttributeAtVertex(uv, vertices[id]), GetAttributeAtVertex(uv, 1));
}
"""


def translate(tmp_path, source, suffix):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    if shutil.which("dxc") is not None:
        shader = tmp_path / "program.hlsl"
        shader.write_text(code, encoding="utf-8")
        for target in ([], ["-spirv", "-fspv-target-env=vulkan1.1"]):
            command = ["dxc", *target, "-T", "ps_6_1", "-E", "PSMain", str(shader)]
            run = subprocess.run(command, capture_output=True, text=True, check=False)
            assert run.returncode == 0, run.stderr
            assert "ttributeAtVertex" in run.stdout or "PerVertexKHR" in run.stdout
    return code


def test_per_vertex_arrays_are_read_at_each_vertex(tmp_path):
    code = translate(tmp_path, GLSL, "frag")
    for declaration in ("float3 colour", "float weight", "int kind"):
        assert re.search(rf"nointerpolation {declaration}\s*: TEXCOORD\d;", code), code
    assert "pervertex" not in code
    assert "GetAttributeAtVertex(input.colour, 2).zyx" in code
    assert "GetAttributeAtVertex(input.kind, 1)" in code
    for vertex in range(3):
        assert f"GetAttributeAtVertex(input.weight, {vertex})" in code
    assert "(i == 0)" in code and "(i == 1)" in code
    assert set(re.findall(r"GetAttributeAtVertex\([\w.]+, ([^)]*)\)", code)) == set(
        "012"
    )


def test_a_variable_vertex_index_selects_among_literal_ones(tmp_path):
    code = translate(tmp_path, SLANG, "slang")
    assert set(re.findall(r"GetAttributeAtVertex\(uv, ([^)]*)\)", code)) == set("012")
    assert "GetAttributeAtVertex(uv, 1))" in code


@pytest.mark.parametrize(
    "use",
    ["vec3 copy[3] = colour; result.x = copy[0].x;", "result.x = colour[next++].x;"],
    ids=["whole", "side-effect"],
)
def test_other_uses_of_a_per_vertex_array_read_a_copy(tmp_path, use):
    source = GLSL.replace("    vec3 total", f"    int next = 0; {use}\n    vec3 total")
    code = translate(tmp_path, source, "frag")
    for vertex in range(3):
        assert re.search(
            rf"colour\[{vertex}\] = GetAttributeAtVertex\([\w.]+, {vertex}\);", code
        ), code


PARAMETER = """shader P { fragment {
    vec4 main(pervertex vec3 colour[3] @location(0), pervertex float weight[3] @location(1)) @gl_FragColor {
        %s
    }
} }
"""


def test_per_vertex_entry_parameters(tmp_path):
    body = "return vec4(colour[1] * weight[0], 1.0);"
    code = translate(tmp_path, PARAMETER % body, "cgl")
    assert "GetAttributeAtVertex(colour, 1) * GetAttributeAtVertex(weight, 0)" in code
    body = "return vec4(colour[2] * gl_BaryCoordEXT.x, 1.0);"
    code = translate(tmp_path, PARAMETER % body, "cgl")
    assert re.search(r"colour, 2\) \* [\w.]+\), 1\.0\)", code), code
    whole = "vec3 copy[3] = colour; return vec4(copy[1], weight[0]);"
    code = translate(tmp_path, PARAMETER % whole, "cgl")
    assert re.search(r"\[1\] = GetAttributeAtVertex\(\w+, 1\);", code), code


def test_an_evaluated_input_keeps_its_width(tmp_path):
    source = """float4 PSMain(float3 c : C, uint i : SV_SampleIndex) : SV_Target {
        return float4(EvaluateAttributeAtSample(c, i) * 2.0, 1.0);
    }"""
    path = tmp_path / "evaluated.hlsl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "float4((EvaluateAttributeAtSample(c, i) * 2.0), 1.0)" in code
