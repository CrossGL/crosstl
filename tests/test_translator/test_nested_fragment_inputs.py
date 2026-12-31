"""A fragment input can also be a member of another stage's output."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import WebGLLoweringRefused
from crosstl.translator.codegen.metal_varyings import MetalVaryingLinkError
from crosstl.translator.codegen.wgsl_stage_io import WGSLStageIOUnsupportedError
from tests.test_translator.test_fragment_rate_barycentrics import _compile_metal
from tests.test_translator.test_per_vertex_values import compile_stages, run
from tools.coverage import tint

PER_VERTEX = """
struct Attr { nointerpolation float2 uv : TEXCOORD3; };
struct Data { Attr extra; };
struct Out { float4 pos : SV_Position; Data a; };
Out VSMain(uint i : SV_VertexID) {
    Out o;
    o.pos = float4(i == 2 ? 3 : -1, i == 1 ? 3 : -1, 0, 1);
    o.a.extra.uv = float2(i, i * i);
    return o;
}
float4 PSMain(float4 position : SV_Position, Attr v) : SV_Target {
    return float4(GetAttributeAtVertex(v.uv, 1), v.uv + position.xy);
}
"""

RATE = """
struct Attr { nointerpolation uint rate : SV_ShadingRate; float2 uv : TEXCOORD3; };
struct Out { float4 pos : SV_Position; Attr a; };
Out VSMain(uint i : SV_VertexID) {
    Out o;
    o.pos = float4(i == 2 ? 3 : -1, i == 1 ? 3 : -1, 0, 1);
    o.a.uv = float2(i, i * i);
    o.a.rate = 5u;
    return o;
}
float4 PSMain(float4 position : SV_Position, Attr v) : SV_Target {
    return float4(v.uv, float(v.rate), position.x);
}
"""

# Only the fragment shader mentions the rate. The vertex shader still writes the same texture coordinates.
FIXED = (
    RATE.replace("struct Out", "struct Tex { float2 uv : TEXCOORD3; };\nstruct Out")
    .replace("Attr a;", "Tex a;")
    .replace("o.a.rate = 5u;", "")
)


def translate(tmp_path, source, target):
    path = tmp_path / "program.hlsl"
    path.write_text(source, encoding="utf-8")
    options = {"zero_base_vertex": True} if target == "wgsl" else {}
    return crosstl.translate(
        str(path), backend=target, format_output=False, source_options=options
    )


@pytest.mark.parametrize(
    "source", [PER_VERTEX, RATE, FIXED], ids=["vertex", "requested", "fixed"]
)
def test_each_hlsl_stage_compiles(tmp_path, source):
    program = tmp_path / "program.hlsl"
    for text in (source, translate(tmp_path, source, "directx")):
        program.write_text(text, encoding="utf-8")
        for stage in ("vs", "ps"):
            run("dxc", "-T", stage + "_6_4", "-E", stage.upper() + "Main", program)


def test_vertex_output_stays_a_vector_on_metal(tmp_path):
    code = translate(tmp_path, PER_VERTEX, "metal")
    assert "float2 uv [[user(TEXCOORD3)]] [[flat]];" in code
    assert "vertex_value<float2> uv [[user(TEXCOORD3)]];" in code
    assert ".uv = o.a.extra.uv;" in code
    assert re.search(
        r"v\.uv = (\w+)\.uv\[0\];\s*return float4\(\1\.uv\[1\], v\.uv", code
    )
    _compile_metal(tmp_path, code)


def test_a_glsl_vertex_still_writes_one_value(tmp_path):
    code = translate(tmp_path, PER_VERTEX, "opengl")
    place = re.search(r"layout\(location = (\d+)\) flat out vec2 uv;", code)[1]
    assert f"layout(location = {place}) pervertexEXT in vec2 uv[3];" in code
    assert "uv = o.a.extra.uv;" in code
    assert "v.uv = uv[0];" in code
    assert "vec4(uv[1]," in code
    path = tmp_path / "generated.glsl"
    path.write_text(code, encoding="utf-8")
    for stage in ("vertex", "fragment"):
        run(
            "glslangValidator",
            "-G",
            "-S",
            stage[:4],
            f"-DGL_{stage.upper()}_SHADER=1",
            path,
            "-o",
            tmp_path / f"{stage}.spv",
        )


@pytest.mark.parametrize("target", ["wgsl", "vulkan"])
def test_only_fragment_input_becomes_an_array(tmp_path, target):
    code = translate(tmp_path, PER_VERTEX, target)
    if target == "wgsl":
        location = re.search(r"@location\((\d+)\) uv: vec2<f32>", code)[1]
        assert (
            f"@location({location}) @interpolate(per_vertex) uv: array<vec2<f32>, 3>"
            in code
        )
        assert "stage_output.uv = o.a.extra.uv;" in code
        assert "v.uv = received_v.uv[0];" in code
        assert "return vec4<f32>(received_v.uv[1]," in code
    else:
        locations = dict(re.findall(r"OpDecorate (%\d+) Location (\d+)", code))
        output = re.search(r"OpDecorate (%\d+) Flat", code)[1]
        received = re.search(r"OpDecorate (%\d+) PerVertexKHR", code)[1]
        assert output != received and locations[output] == locations[received]
    compile_stages(tmp_path, code, target)


@pytest.mark.parametrize(
    "target,error",
    [
        ("wgsl", WGSLStageIOUnsupportedError),
        ("metal", MetalVaryingLinkError),
        ("webgl", WebGLLoweringRefused),
    ],
)
def test_a_vertex_rate_request_cannot_be_replaced_by_zero(tmp_path, target, error):
    with pytest.raises(error, match="(?i)shading ?rate"):
        translate(tmp_path, RATE, target)


def test_dawn_links_fixed_rate_fragment_to_nested_vertex_output(tmp_path):
    code = translate(tmp_path, FIXED, "wgsl")
    assert "v.rate = u32(0);" in code
    locations = re.findall(r"@location\((\d+)\) uv: vec2<f32>", code)
    assert len(locations) == 2 and locations[0] == locations[1]
    node, package = shutil.which("node"), tint.package()
    if not (node and package):
        pytest.skip("Dawn pipeline validation requires Node.js and the WebGPU package")
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            """
import { readFileSync } from 'node:fs';
const { create, globals } = await import(process.argv[1]);
Object.assign(globalThis, globals);
const gpu = create(['backend=null']);
const adapter = await gpu.requestAdapter();
const device = await adapter.requestDevice();
const module = device.createShaderModule({ code: readFileSync(0, 'utf8') });
await device.createRenderPipelineAsync({
  layout: 'auto', vertex: {module, entryPoint: 'vertex_main'},
  fragment: {module, entryPoint: 'fragment_main', targets: [{format: 'rgba8unorm'}]},
});
device.destroy();
process.exit(0);
""",
            (package / "index.js").resolve().as_uri(),
        ],
        input=code,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
