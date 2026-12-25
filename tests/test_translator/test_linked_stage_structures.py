"""Vertex and pixel stages link nested, flat and shared interface structures field by field."""

import re
import shutil
import subprocess

import pytest

import crosstl

# https://github.com/CrossGL/crosstl/issues/4552
NESTED_OUTPUT = """
struct Attr { float2 uv : TEXCOORD0; };
struct VsOut { Attr a; float4 pos : SV_Position; };
VsOut VSMain(Attr input) {
    VsOut o; o.a = input; o.pos = float4(input.uv, 0.0, 1.0); return o;
}
float4 PSMain(Attr v) : SV_Target { return float4(v.uv, 0.0, 1.0); }
"""
DEEP = """
struct Color { float4 tint : COLOR0; nointerpolation uint id : COLOR1; };
struct Attr { float2 uv : TEXCOORD0; Color c; };
struct VsOut { float4 pos : SV_Position; Attr a; float3 n : NORMAL; };
VsOut make(float2 uv, uint id) {
    VsOut o;
    o.a.uv = uv; o.a.c.tint = float4(1, 2, 3, 4); o.a.c.id = id;
    o.n = float3(1, 2, 3); o.pos = float4(uv, 0, 1);
    return o;
}
VsOut VSMain(float2 uv : TEXCOORD0, uint id : BLENDINDICES) {
    if (uv.x > 2.0) { VsOut o = make(uv, 7u); return o; }
    return make(uv, id);
}
float4 PSMain(VsOut v) : SV_Target {
    Attr a = v.a;
    return a.c.tint * float(v.a.c.id) + float4(a.uv, v.n.xy);
}
"""
OUT_PARAMETER = NESTED_OUTPUT.replace(
    "VsOut VSMain(Attr input) {\n    VsOut o;",
    "void VSMain(Attr input, out VsOut o) {\n   ",
).replace(" return o;", "")
SHARED_INPUT = """
struct Attr { float2 uv : TEXCOORD0; };
struct VsOut { float2 uv : TEXCOORD0; float4 pos : SV_Position; };
float2 twice(Attr a) { return a.uv * 2; }
VsOut VSMain(Attr input) {
    VsOut o; o.uv = twice(input); o.pos = float4(input.uv, 0.0, 1.0); return o;
}
float4 PSMain(Attr v) : SV_Target { return float4(v.uv + twice(v), 0.0, 1.0); }
"""
SHARED_READ_BY_MEMBER = SHARED_INPUT.replace(" + twice(v)", "").replace(
    "twice(input)", "input.uv"
)
PASS_THROUGH = """
struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
V VSMain(V i) { i.uv *= 2.0; return i; }
float4 PSMain(V i) : SV_Target { return float4(i.uv, i.pos.xy); }
"""
SOURCES = {
    "nested": NESTED_OUTPUT,
    "deep": DEEP,
    "out": OUT_PARAMETER,
    "shared": SHARED_INPUT,
    "shared-members": SHARED_READ_BY_MEMBER,
    "pass-through": PASS_THROUGH,
}


def translate(tmp_path, source, backend):
    path = tmp_path / "stages.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", SOURCES)
def test_glsl_stages_compile_and_link(tmp_path, name):
    code = translate(tmp_path, SOURCES[name], "opengl")
    sent = re.findall(r"layout\(location = (\d+)\) (?:flat )?out (\w+) \w+;", code)
    vertex, _, fragment = code.rpartition("#ifdef GL_FRAGMENT_SHADER")
    read = re.findall(
        r"layout\(location = (\d+)\) (?:flat )?in (\w+) \w+;",
        code.split("#ifdef GL_FRAGMENT_SHADER", 1)[1].split("#endif", 1)[0],
    )
    assert read and set(read) <= set(sent)
    if shutil.which("glslangValidator") is None:
        pytest.skip("glslangValidator is not installed")
    for stage in ("vert", "frag"):
        (tmp_path / f"a.{stage}").write_text(code)
    run(["glslangValidator", "-l", "a.vert", "a.frag"], tmp_path)


@pytest.mark.parametrize("name", SOURCES)
def test_spirv_stages_share_locations(tmp_path, name):
    code = translate(tmp_path, SOURCES[name], "vulkan")
    locations = {
        kind: set(
            re.findall(
                rf"OpDecorate (%\d+) Location (\d+)(?=[\s\S]*\n\1 = OpVariable %\d+ {kind})",
                code,
            )
        )
        for kind in ("Input", "Output")
    }
    entry = re.search(r'OpEntryPoint Fragment %\d+ "\w+"(.*)', code).group(1).split()
    vertex = re.search(r'OpEntryPoint Vertex %\d+ "\w+"(.*)', code).group(1).split()
    read = {place for item, place in locations["Input"] if item in entry}
    sent = {place for item, place in locations["Output"] if item in vertex}
    assert read and read <= sent
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        pytest.skip("SPIRV-Tools are not installed")
    (tmp_path / "a.spvasm").write_text(code)
    run(["spirv-as", "a.spvasm", "-o", "a.spv", "--target-env", "vulkan1.1"], tmp_path)
    run(["spirv-val", "--target-env", "vulkan1.1", "a.spv"], tmp_path)


@pytest.mark.parametrize("name", SOURCES)
def test_metal_fragment_inputs_are_varyings(tmp_path, name):
    code = translate(tmp_path, SOURCES[name], "metal")
    argument = re.search(r"fragment float4 PSMain\((\w+) ", code).group(1)
    members = re.search(rf"struct {argument} {{(.*?)}};", code, re.S).group(1)
    assert "[[user(TEXCOORD0)]]" in members
    assert "[[attribute(" not in members


@pytest.mark.parametrize("name", SOURCES)
def test_hlsl_keeps_the_source_structures(tmp_path, name):
    code = translate(tmp_path, SOURCES[name], "directx")
    assert "Interface" not in code
    if shutil.which("dxc") is None:
        pytest.skip("dxc is not installed")
    (tmp_path / "a.hlsl").write_text(code)
    for profile, entry in (("vs_6_0", "VSMain"), ("ps_6_0", "PSMain")):
        run(["dxc", "-T", profile, "-E", entry, "a.hlsl"], tmp_path)
