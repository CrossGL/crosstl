"""Vertices of geometry, hull and domain shaders that hold structures, arrays and matrices.

GLSL, SPIR-V, Metal and Rust have no semantics inside a nested structure, so each innermost member becomes a varying of
its own, the same one in every stage. Drawing the program on a Vulkan driver checks that the stages agree on them.
"""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import vulkan_environment
from tests.metal_compiler import compile_where_available
from tests.test_translator.test_memory_pointers import _vulkan_runtime

PROGRAM = """
struct Attr { float2 uv : TEXCOORD0; float3 n : NORMAL; };
struct Light { float3 dir : LIGHTDIR; float2 k[2] : LIGHTK; };
struct VSOut {
    Attr a; float4 pos : SV_Position; float4 extra[2] : EXTRA; Light l[2]; float2x3 m : ROT; float2 t[2][3] : MANY;
};
VSOut VSMain(float4 p : POSITION) {
    VSOut o;
    o.pos = p; o.a.uv = p.xy; o.a.n = p.xyz * 2; o.extra[0] = p; o.extra[1] = p.wzyx;
    for (int i = 0; i < 2; i++) {
        o.l[i].dir = p.xyz * (i + 1); o.l[i].k[0] = p.xy + i; o.l[i].k[1] = p.zw - i;
    }
    o.m = float2x3(p.xyz, p.yzw);
    for (int j = 0; j < 6; j++) o.t[j / 3][j % 3] = p.xw * j;
    return o;
}
struct GSOut {
    float4 pos : SV_Position; Attr a; float4 extra[2] : EXTRA; Light l[2]; float2x3 m : ROT; float2 t[2][3] : MANY;
};
GEOMETRY
float4 PSMain(GSOut i) : SV_Target {
    return float4(i.a.uv.x + i.a.n.x * 3, i.extra[1].x + i.l[1].dir.y + i.l[0].k[1].x * 7,
                  i.m[1][2] + i.m[0][1] * 5, i.t[1][2].y + i.t[0][1].x);
}
"""
WHOLE = """
void emit(VSOut v, float4 at, inout TriangleStream<GSOut> stream) {
    GSOut o; o.pos = at; o.a = v.a; o.extra = v.extra; o.l = v.l; o.m = v.m; o.t = v.t; o.t[1][2] += 5;
    stream.Append(o);
}
[maxvertexcount(3)]
void GSMain(point VSOut input[1], inout TriangleStream<GSOut> stream) {
    VSOut v = input[0];
    v.a.n.x += input[0].extra[1].y;
    emit(v, float4(-1, -1, 0, 1), stream);
    emit(v, float4(-1, 3, 0, 1), stream);
    emit(v, float4(3, -1, 0, 1), stream);
}
"""
MEMBERS = """
GSOut make(float4 at, float2 uv, float3 n) { GSOut o = (GSOut)0; o.pos = at; o.a.uv = uv; o.a.n = n; return o; }
[maxvertexcount(3)]
void GSMain(point VSOut input[1], inout TriangleStream<GSOut> stream) {
    for (int c = 0; c < 3; c++) {
        GSOut o = make(float4(c == 2 ? 3 : -1, c == 1 ? 3 : -1, 0, 1), input[0].a.uv, input[0].a.n);
        o.a.n.x += input[0].extra[1].y;
        for (int k = 0; k < 2; k++) o.extra[k] = input[0].extra[k];
        o.l[1].dir = input[0].l[1].dir;
        o.l[0].k[1] = input[0].l[0].k[1];
        o.m = input[0].m;
        o.t[0] = input[0].t[0];
        o.t[1][2] = input[0].t[1][2] + 5;
        stream.Append(o);
    }
}
"""
# The vertices that the runner of the conformance tests draws, one for each pixel of a row.
POSITIONS = [
    (-0.75, 0.25, 0.5, 1.0),
    (0.125, -0.375, 0.75, 1.5),
    (0.5, 0.875, 0.25, 2.0),
    (-0.25, -0.625, 1.0, 0.75),
]


def _translate(tmp_path, source, target, name="program.hlsl", source_backend="directx"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=target, format_output=False, source_backend=source_backend
    )


def _run(*command, env=None):
    done = subprocess.run(
        [str(part) for part in command], capture_output=True, text=True, env=env
    )
    assert done.returncode == 0, done.stdout + done.stderr


def _spirv_stages(tmp_path, code, target, stages):
    """The SPIR-V file of each stage of ``code``, checked by the validator."""
    names = {
        "vert": "VERTEX",
        "tesc": "TESS_CONTROL",
        "tese": "TESS_EVALUATION",
        "geom": "GEOMETRY",
        "frag": "FRAGMENT",
    }
    files = []
    for stage in stages:
        module = tmp_path / f"{target}.{stage}.spv"
        if target == "opengl":
            text = tmp_path / f"stage.{stage}"
            text.write_text(code)
            macro = f"-DGL_{names[stage]}_SHADER=1"
            _run("glslangValidator", "-V", "-S", stage, macro, text, "-o", module)
        else:
            text = tmp_path / "module.spvasm"
            text.write_text(re.sub(r'(OpEntryPoint \w+ %\S+ )"\w+"', r'\1"main"', code))
            _run("spirv-as", "--target-env", "vulkan1.1", text, "-o", module)
        _run("spirv-val", "--target-env", "vulkan1.1", module)
        files.append(module)
    return files


def _need(*tools):
    for tool in tools:
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} is not installed")


@pytest.mark.parametrize("target", ["opengl", "vulkan"])
@pytest.mark.parametrize("geometry", [WHOLE, MEMBERS], ids=["whole", "members"])
def test_the_values_pass_through_the_geometry_shader(tmp_path, geometry, target):
    _need("glslangValidator", "spirv-as", "spirv-val")
    code = _translate(tmp_path, PROGRAM.replace("GEOMETRY", geometry), target)
    vertex, reader, fragment = _spirv_stages(
        tmp_path, code, target, ("vert", "geom", "frag")
    )
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    image = tmp_path / "image.bin"
    runner = env["CROSSTL_CONFORMANCE_VKRUN"]
    _run(
        runner,
        "--capture-vertices",
        vertex,
        fragment,
        "main",
        image,
        reader,
        env=vulkan_environment(env),
    )
    row = struct.unpack("<64f", image.read_bytes())[16:32]
    for column, (x, y, z, w) in enumerate(POSITIONS):
        expected = (
            x + (2 * x + z) * 3,
            w + 2 * y + 7 * z,
            w + 5 * y,
            5 * w + 5 + x,
        )
        assert row[4 * column : 4 * column + 4] == pytest.approx(expected, abs=1e-5)


def test_an_input_that_is_read_by_member_needs_no_copy(tmp_path):
    code = _translate(tmp_path, PROGRAM.replace("GEOMETRY", MEMBERS), "opengl")
    geometry = code.split("void main()")[2]
    assert "VSOut input" not in geometry
    assert re.search(r"o\.l\[1\]\.dir = \w*l_1_dir\[0\];", geometry)


TESSELLATION = """
struct Attr { float2 uv : TEXCOORD0; float3 n : NORMAL; };
struct Point { Attr a; float4 pos : POSITION; float4 extra[2] : TEXCOORD4; };
struct Patch { float e[3] : SV_TessFactor; float i : SV_InsideTessFactor; Attr at[2]; float2 pc[2] : TEXCOORD8; };
struct Out { float4 pos : SV_Position; Attr a; float4 extra[2] : TEXCOORD4; };
Point VSMain(float4 p : POSITION) {
    Point o; o.pos = p; o.a.uv = p.xy; o.a.n = p.xyz; o.extra[0] = p; o.extra[1] = p.wzyx; return o;
}
Patch pc(InputPatch<Point, 3> ip) {
    Patch o;
    o.e[0] = o.e[1] = o.e[2] = 2; o.i = 1;
    o.at[0] = ip[0].a; o.at[1] = ip[2].a;
    o.pc[0] = ip[0].a.uv; o.pc[1] = ip[1].extra[1].xy;
    return o;
}
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")] [outputcontrolpoints(3)]
[patchconstantfunc("pc")]
Point HSMain(InputPatch<Point, 3> ip, uint i : SV_OutputControlPointID) {
    Point o = ip[i]; o.extra[0] = ip[i].extra[1]; return o;
}
[domain("tri")]
Out DSMain(Patch c, float3 b : SV_DomainLocation, const OutputPatch<Point, 3> p) {
    Out o;
    o.pos = p[0].pos * b.x + p[1].pos * b.y + p[2].pos * b.z;
    o.a = p[0].a; o.a.uv += c.pc[1] + c.at[1].uv; o.extra = p[1].extra;
    return o;
}
float4 PSMain(Out i) : SV_Target { return float4(i.a.uv, i.a.n.xy) + i.extra[1]; }
"""


@pytest.mark.parametrize("target", ["opengl", "vulkan"])
def test_tessellation_stages_take_structures_in_their_control_points(tmp_path, target):
    # The patch-constant function has the name of a patch constant, so it gets another one.
    code = _translate(tmp_path, TESSELLATION, target)
    _need("glslangValidator", "spirv-as", "spirv-val")
    stages = ("vert", "tesc", "tese", "frag") if target == "opengl" else ("vert",)
    _spirv_stages(tmp_path, code, target, stages)
    if target == "vulkan":
        return
    declared = re.findall(
        r"#if(.*)\nlayout\(location = (\d+)\) (patch )?(in|out) (\w+ \w+)", code
    )
    control = {
        name.replace("tc_out_", ""): location
        for stage, location, patch, way, name in declared
        if "CONTROL" in stage and way == "out" and not patch
    }
    evaluated = {
        name.replace("te_in_", ""): location
        for stage, location, patch, way, name in declared
        if "EVALUATION" in stage and way == "in" and not patch
    }
    assert control == evaluated
    assert sorted(control) == ["vec2 uv", "vec3 n", "vec4 extra", "vec4 pos"]


def test_a_renamed_patch_constant_function_is_the_one_that_the_hull_shader_names(
    tmp_path,
):
    code = _translate(tmp_path, TESSELLATION, "directx")
    name = re.search(r'\[patchconstantfunc\("(\w+)"\)\]', code).group(1)
    assert name != "pc"
    assert re.search(rf"\bPatch {name}\(", code)


def test_metal_mesh_vertices_have_no_nested_structures(tmp_path):
    code = _translate(tmp_path, PROGRAM.replace("GEOMETRY", WHOLE), "metal")
    vertex = re.search(r"mesh<(\w+), void, 3, 1, topology::triangle>", code).group(1)
    members = re.search(rf"struct {vertex} \{{(.*?)\n\}};", code, re.S).group(1)
    declared = [line.strip() for line in members.strip().splitlines()]
    assert "float2 uv [[user(TEXCOORD0)]];" in declared
    assert "float3 l_1_dir [[user(LIGHTDIR1)]];" in declared
    assert all("[[" in line and "[2]" not in line for line in declared)
    # The host fills a buffer with the structure that the shader declares.
    assert re.search(r"const device VSOut\s?\* ?GSMain_input_points", code)
    compile_where_available(tmp_path, code)


def test_rust_puts_the_vertex_before_the_elements_of_a_member(tmp_path):
    source = """
struct Attr { float2 uv : TEXCOORD0; float3 n : NORMAL; };
struct VSOut { Attr a; float4 pos : SV_Position; float4 extra[2] : TEXCOORD4; };
[maxvertexcount(3)]
void GSMain(triangle VSOut input[3], inout TriangleStream<VSOut> stream) {
    for (int i = 0; i < 3; i++) { VSOut o = input[i]; o.extra[1] = input[0].extra[0]; stream.Append(o); }
}
"""
    code = _translate(tmp_path, source, "rust")
    assert re.search(r"in_extra: \[\[Vec4; 2\]; 3\]", code)
    assert re.search(r"out_extra: &mut \[Vec4; 2\]", code)
