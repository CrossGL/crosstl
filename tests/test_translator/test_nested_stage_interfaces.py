"""Vertex and fragment structures that contain another structure with semantics (#4552)."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.nested_stage_interfaces import (
    NestedStageInterfaceError,
)

LINKED = """struct Attr { float2 uv : TEXCOORD0; };
struct VsOut { Attr a; float4 pos : SV_Position; };
VsOut VSMain(Attr input) { VsOut o; o.a = input; o.pos = float4(input.uv, 0.0, 1.0); return o; }
float4 PSMain(Attr v) : SV_Target { return float4(v.uv, 0.0, 1.0); }
"""

DEEP = """struct In { float2 uv : TEXCOORD0; float3 n : NORMAL; float4 p : POSITION; };
struct Lit { nointerpolation float3 n : NORMAL; float w : TEXCOORD4; };
struct Pair { float2 a; float3 b; };
struct Attr { float2 uv : TEXCOORD0; Lit lit; };
struct VsOut { Attr a; Pair q : TEXCOORD5; float4 pos : SV_Position; };
struct Targets { float4 c : SV_Target0; float4 d : SV_Target1; };
struct PsOut { Targets t; float z : SV_Depth; };
VsOut VSMain(In i) {
    VsOut o;
    o.a.uv = i.uv; o.a.lit.n = i.n; o.a.lit.w = 1; o.pos = i.p; o.q.a = i.uv; o.q.b = i.n * 2;
    if (i.uv.x > 1) return o;
    o.a.lit.w = 3;
    return o;
}
PsOut PSMain(VsOut v) {
    PsOut o;
    o.t.c = float4(v.a.uv, v.a.lit.w, 1);
    o.t.d = float4(v.a.lit.n * v.q.b, v.q.a.x);
    o.z = v.pos.z;
    return o;
}
"""

# One structure without nesting for a vertex input and an interface between stages.
SHARED = """struct Attr { float2 uv : TEXCOORD0; };
struct VsOut { float2 uv : TEXCOORD0; float4 pos : SV_Position; };
VsOut VSMain(Attr input) { VsOut o; o.uv = input.uv; o.pos = float4(input.uv, 0.0, 1.0); return o; }
float4 PSMain(Attr v) : SV_Target { return float4(v.uv, 0.0, 1.0); }
"""
COPIED = SHARED.replace("{ return float4(v.uv", "{ Attr w = v; return float4(w.uv")

TARGETS = ("directx", "opengl", "vulkan", "metal", "wgsl", "slang", "rust")


def _translate(tmp_path, source, target, suffix=".hlsl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _commands(tmp_path, target, code):
    """The compiler runs that check ``code``, for the targets with a compiler this suite can install."""
    if target == "directx":
        path = tmp_path / "out.hlsl"
        path.write_text(code)
        return [
            ["dxc", "-T", "vs_6_0", "-E", "VSMain", str(path)],
            ["dxc", "-T", "ps_6_0", "-E", "PSMain", str(path)],
        ]
    if target == "opengl":
        commands = []
        # glslang defines GL_VERTEX_SHADER or GL_FRAGMENT_SHADER from the file's stage.
        for stage in ("vert", "frag"):
            path = tmp_path / f"out.{stage}"
            path.write_text(code)
            commands.append(["glslangValidator", str(path)])
        return commands
    if target == "wgsl":
        path = tmp_path / "out.wgsl"
        path.write_text(code)
        return [["naga", str(path)]]
    if target == "vulkan":
        path, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
        path.write_text(code)
        return [
            ["spirv-as", str(path), "-o", str(binary)],
            ["spirv-val", str(binary)],
        ]
    return []


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "source", [LINKED, DEEP, SHARED, COPIED], ids=["linked", "deep", "shared", "copied"]
)
def test_nested_interface_structures_compile(tmp_path, target, source):
    code = _translate(tmp_path, source, target)
    for command in _commands(tmp_path, target, code):
        if shutil.which(command[0]) is None:
            continue
        ran = subprocess.run(command, capture_output=True, text=True, timeout=120)
        assert ran.returncode == 0, ran.stdout + ran.stderr + code


def test_metal_members_keep_their_semantics_and_modifiers(tmp_path):
    code = _translate(tmp_path, DEEP, "metal")
    vertex = re.search(r"struct VsOutInterface \{(.*?)\};", code, re.S).group(1)
    assert [line.strip() for line in vertex.strip().splitlines()] == [
        "float2 uv [[user(TEXCOORD0)]];",
        "float3 n [[user(NORMAL0)]] [[flat]];",
        "float w [[user(TEXCOORD4)]];",
        # Pair's semantic numbers its members in order.
        "float2 a [[user(TEXCOORD5)]];",
        "float3 b [[user(TEXCOORD6)]];",
        "float4 pos [[position]];",
    ]
    assert "float4 d [[color(1)]];" in code
    # Both returns of the vertex entry point write the whole interface.
    assert code.count("stage_output.w = o.a.lit.w;") == 2


def test_a_metal_varying_is_not_an_attribute(tmp_path):
    code = _translate(tmp_path, SHARED, "metal")
    assert "fragment float4 PSMain(AttrInterface v [[stage_in]])" in code, code
    assert "return float4(v.uv, 0.0, 1.0);" in code
    interface = re.search(r"struct AttrInterface \{(.*?)\};", code, re.S).group(1)
    assert interface.split() == ["float2", "uv", "[[user(TEXCOORD0)]];"]


def test_an_out_parameter_is_written_before_each_return(tmp_path):
    source = """struct Attr { float2 uv : TEXCOORD0; };
struct VsOut { Attr a; float4 pos : SV_Position; };
void VSMain(float4 p : POSITION, out VsOut o) {
    o.a.uv = p.xy;
    o.pos = p;
    if (p.x > 1) return;
    o.a.uv = p.zw;
}
"""
    code = _translate(tmp_path, source, "metal")
    assert code.count("o_a_uv = o.a.uv;") == 2, code
    code = _translate(tmp_path, source, "wgsl")
    for command in _commands(tmp_path, "wgsl", code):
        if shutil.which(command[0]):
            ran = subprocess.run(command, capture_output=True, text=True, timeout=120)
            assert ran.returncode == 0, ran.stderr + code


def test_a_missing_nested_semantic_is_still_reported(tmp_path):
    source = LINKED.replace(
        "float4 PSMain(Attr v)", "float4 PSMain(float2 v : TEXCOORD3)"
    ).replace("v.uv", "v")
    with pytest.raises(ValueError, match="Missing cross-stage interface.*texcoord3"):
        _translate(tmp_path, source, "opengl")


@pytest.mark.parametrize("target", ["opengl", "metal", "wgsl", "vulkan"])
@pytest.mark.parametrize(
    "member",
    ["Attr a[2] : TEXCOORD0;", "Wide a : TEXCOORD0;"],
    ids=["array-of-structures", "matrix-under-a-semantic"],
)
def test_members_without_one_location_each_are_refused(tmp_path, target, member):
    source = f"""struct Attr {{ float2 uv; }};
struct Wide {{ float4x4 m; }};
struct VsOut {{ {member} float4 pos : SV_Position; }};
VsOut VSMain(float4 p : POSITION) {{ VsOut o = (VsOut)0; o.pos = p; return o; }}
"""
    with pytest.raises(NestedStageInterfaceError) as refused:
        _translate(tmp_path, source, target)
    assert refused.value.code == "project.translate.nested-stage-interface-unsupported"


BLOCK_VERTEX = """#version 460
layout (location = 0) in vec3 inPos;
layout (location = 1) out VertexData {
    vec2 uv;
    mat2 basis;
    vec4 pair[2];
    layout (location = 8) flat uint index;
} data;
layout (location = 9) out vec3 after;
void main() {
    data.uv = inPos.xy;
    data.basis = mat2(1.0);
    data.pair[0] = vec4(0.0);
    data.pair[1] = vec4(inPos, 1.0);
    data.index = 3u;
    after = inPos;
    gl_Position = vec4(inPos, 1.0);
}
"""


def test_wgsl_members_of_a_glsl_block_take_the_locations_of_the_block(tmp_path):
    wgsl = _translate(tmp_path, BLOCK_VERTEX, "wgsl", ".vert")
    interface = re.search(r"struct VertexOutputInterface \{(.*?)\};", wgsl, re.S)
    assert re.findall(r"@location\((\d)\)", interface.group(1)) == list("1234589")
    for command in _commands(tmp_path, "wgsl", wgsl):
        if shutil.which(command[0]):
            ran = subprocess.run(command, capture_output=True, text=True, timeout=120)
            assert ran.returncode == 0, ran.stderr + wgsl


def test_shared_functions_are_read_once(tmp_path, monkeypatch):
    """Each entry point sees every function of the program: reading them per entry point is quadratic."""
    from crosstl.translator.semantics import nested_stage_interfaces as module

    helpers = "".join(f"float h{i}(float a) {{ return a; }}\n" for i in range(8))
    kernels = "".join(
        f"kernel void k{i}(device float* o [[buffer(0)]]) {{ o[0] = h{i}(o[1]); }}\n"
        for i in range(8)
    )
    source = tmp_path / "many.metal"
    source.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct In { float2 uv; }; struct V { float4 p [[position]]; In in; };\n"
        "vertex V vs(uint i [[vertex_id]]) { V v; v.p = float4(i); v.in.uv = float2(i); return v; }\n"
        + helpers
        + kernels,
        encoding="utf-8",
    )
    walked = []
    walk = module._walk
    monkeypatch.setattr(
        module, "_walk", lambda node: (walked.append(id(node)), walk(node))[1]
    )
    crosstl.translate(str(source), "vulkan", format_output=False)
    assert 0 < len(walked) <= 2 * len(set(walked))
    assert len(walked) < 40
