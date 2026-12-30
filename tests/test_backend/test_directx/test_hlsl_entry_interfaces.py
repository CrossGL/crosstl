"""Entry point interfaces of HLSL that other languages spell differently.

GLSL output read ``inout`` entry parameters before anything wrote them, declared vertex inputs of structure type, and
stored the sample mask into the whole ``gl_SampleMask`` array; an entry that used an ``out`` structure as a whole named
an undeclared variable on every target.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

VALIDATORS = {
    "directx": ("dxc", ".hlsl"),
    "opengl": ("glslangValidator", ".glsl"),
    "wgsl": ("naga", ".wgsl"),
}


def translate(tmp_path, source, backend, stage="vert"):
    path = tmp_path / "program.hlsl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    tool, suffix = VALIDATORS.get(backend, (None, ""))
    if tool is not None and shutil.which(tool) is not None:
        output = tmp_path / f"output{suffix}"
        output.write_text(code, encoding="utf-8")
        profile, entry = {"vert": ("vs", "VSMain"), "frag": ("ps", "PSMain")}[stage]
        arguments = {
            "directx": ["-T", f"{profile}_6_1", "-E", entry],
            "opengl": ["-S", stage],
        }.get(backend, [])
        command = [tool, *arguments, str(output)]
        run = subprocess.run(command, capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stdout + run.stderr + code
    return code


ATTRIBUTE_NAMES = """
struct O { float4 p : SV_Position; float a : OFFSET; float b : BINDING; float c : Location; float d : FORMAT;
           float e : FLAT; float f : SAMPLE; float g : WIDTH; };
O main(float3 q : POSITION, float z : OFFSET) { O o = (O)0; o.a = z; return o; }
"""


def test_semantics_named_like_attributes_stay_semantics(tmp_path):
    code = translate(tmp_path, ATTRIBUTE_NAMES, "directx")
    for name in ("OFFSET0", "BINDING0", "Location0", "FORMAT0", "FLAT0", "SAMPLE0"):
        assert re.search(rf"float \w\s*: {name};", code), code
    assert "float g: WIDTH;" in code
    assert "float z : OFFSET0" in code
    translate(tmp_path, ATTRIBUTE_NAMES, "opengl")


@pytest.mark.parametrize("name", ["ID", "OUT", "SHARED", "USER", "CONST", "CENTER"])
def test_a_metal_varying_keeps_a_semantic_named_like_a_qualifier(tmp_path, name):
    source = f"""
struct V {{ float4 p : SV_Position; float2 a : {name}; nointerpolation uint b : {name}1; }};
V VSMain(float4 q : POSITION) {{ V v = (V)0; v.p = q; v.a = q.xy; v.b = 3; return v; }}
float4 PSMain(V v) : SV_Target {{ return float4(v.a, v.b, 1); }}
"""
    code = translate(tmp_path, source, "metal")
    assert f"float2 a [[user({name}0)]];" in code
    assert f"uint b [[user({name}1)]] [[flat]];" in code


INOUT = """
void main(inout float4 p : POSITION, inout float2 uv : TEXCOORD0, out float4 o : SV_Position) {
    o = p; uv *= 2; p.x += uv.y;
}
"""


@pytest.mark.parametrize("backend", ["opengl", "metal", "vulkan", "wgsl", "directx"])
def test_an_inout_parameter_starts_with_the_input(tmp_path, backend):
    code = translate(tmp_path, INOUT, backend)
    if backend in {"opengl", "metal"}:
        assert re.search(r"\bp = p_in;\s+uv = uv_in;", code)
    if backend == "vulkan":
        assert len(re.findall(r"OpVariable %\w+ Input", code)) == 2


NESTED = """
struct Inner { float3 normal : NORMAL; float2 uv[2] : TEXCOORD1; };
struct Input { float3 position : POSITION; Inner inner; Inner more[2]; uint id : SV_InstanceID; };
Inner twice(Inner value) { value.normal *= 2; return value; }
float4 main(Input input) : SV_Position {
    Inner inner = twice(input.inner);
    return float4(inner.normal + input.more[1].normal, input.id) + input.more[1].uv[0].xyxy;
}
"""


def test_nested_vertex_inputs_become_one_input_per_field(tmp_path):
    source = NESTED.replace("Inner more[2]; ", "").replace(
        "input.more[1]", "input.inner"
    )
    code = translate(tmp_path, source, "opengl")
    assert not re.search(r"\bin (Inner|Input) ", code)
    assert re.search(r"layout\(location = 1\) in vec3 normal;", code)
    assert re.search(r"layout\(location = 6\) in vec2 uv\[2\];", code)
    assert re.search(r"\w+\.inner\.normal = normal;", code)


def test_an_array_of_vertex_input_structures_takes_consecutive_semantics(tmp_path):
    source = NESTED.replace("Inner inner; Inner more", "Inner more").replace(
        "input.inner", "input.more[0]"
    )
    code = translate(tmp_path, source, "opengl")
    locations = dict(
        re.findall(r"layout\(location = (\d+)\) in \w+ (more_\d_\w+)", code)
    )
    assert sorted(locations.values()) == [
        "more_0_normal",
        "more_0_uv",
        "more_1_normal",
        "more_1_uv",
    ]
    placed = {name: int(location) for location, name in locations.items()}
    assert placed["more_1_uv"] == placed["more_0_uv"] + 2


WHOLE = """
struct Output { float4 colour : SV_Target0; float depth : SV_Depth; };
struct Input { float4 position : SV_Position; float2 uv : TEXCOORD0; };
void add(inout Output o, Input i) { o.colour += i.uv.xyxy; }
Output make(Input i) { Output o; o.colour = i.position; o.depth = 0; return o; }
void main(Input i, out Output o) {
    o = make(i);
    if (i.uv.x > 1) return;
    add(o, i);
    o.depth = i.uv.y;
}
"""


@pytest.mark.parametrize("backend", ["opengl", "metal", "vulkan", "wgsl", "directx"])
def test_an_out_structure_used_as_a_whole(tmp_path, backend):
    code = translate(tmp_path, WHOLE, backend, "frag")
    if backend == "directx":
        assert code.count("o_depth = o.depth;") == 2
    if backend == "opengl":
        assert code.count("gl_FragDepth = o.depth;") == 2


RETURNED = """
struct Output { float4 position : SV_Position; float2 uv : TEXCOORD0; };
Output make(float3 p) { Output o; o.position = float4(p, 1); o.uv = p.xy; return o; }
void shift(inout Output o) { o.uv.x += 1; }
Output main(float3 p : POSITION) { %s }
"""


@pytest.mark.parametrize(
    "body",
    [
        "Output o = make(p); o.uv.y = 2; return o;",
        "Output o; o.position = p.xyzz; o.uv = p.xy; shift(o); return o;",
        "Output o = {p.xyzz, p.xy}; o.uv.y = 2; return o;",
        "Output a = make(p); Output b = {p.xyzz, 1, 2}; if (p.x > 0) return b; return a;",
    ],
    ids=["call", "inout-argument", "braces", "two"],
)
def test_output_structures_used_as_values_reach_glsl(tmp_path, body):
    code = translate(tmp_path, RETURNED % body, "opengl")
    assert re.search(r"gl_Position = ", code)


MASK = """
%s main(nointerpolation uint u : TEXCOORD0, inout uint mask : SV_Coverage, out uint s : SV_StencilRef%s {
    s = u; s >>= 1;
    if (u > 4) { mask = 0; %s }
    mask &= 3; %s
}
"""
VOID = MASK % (
    "void", ", out float4 c : SV_Target0)", "c = 0; return;", "c = mask;"
)  # fmt: skip
VALUE = MASK % ("float4", ") : SV_Target0", "return s;", "return mask;")


@pytest.mark.parametrize("backend", ["opengl", "vulkan", "directx"])
@pytest.mark.parametrize("source", [VOID, VALUE], ids=["void", "value"])
def test_integer_builtin_outputs_keep_the_source_type(tmp_path, backend, source):
    code = translate(tmp_path, source, backend, "frag")
    if backend == "opengl":
        assert "mask = uint(gl_SampleMaskIn[0]);" in code or "mask_in = uint(" in code
        assert code.count("gl_SampleMask[0] = int(mask);") == 2
        assert code.count("gl_FragStencilRefARB = int(s);") == 2


def test_layer_and_viewport_out_parameters(tmp_path):
    source = """
    void main(uint u : TEXCOORD0, out uint l : SV_RenderTargetArrayIndex, out uint v : SV_ViewportArrayIndex,
              out float4 c : SV_Position) { l = u; v = u + l; v >>= 1; c = l; }
    """
    code = translate(tmp_path, source, "opengl")
    assert "gl_Layer = int(l);" in code and "gl_ViewportIndex = int(v);" in code
    assert "out uint gl_Layer" not in code


@pytest.mark.parametrize("backend", ["opengl", "metal", "vulkan", "wgsl", "directx"])
def test_out_parameters_next_to_a_returned_structure(tmp_path, backend):
    source = """
    struct Output { float4 a : SV_Target0; float4 b : SV_Target1; };
    Output main(float4 p : SV_Position, out uint mask : SV_Coverage) {
        Output o = {p, p.yxzw}; mask = 0;
        if (p.x > 3) return o;
        mask = 5; o.b = mask; return o;
    }
    """
    code = translate(tmp_path, source, backend, "frag")
    if backend in {"metal", "wgsl"}:
        assert re.search(r"struct main_outputs \{[^}]*a[^}]*b[^}]*mask", code)


@pytest.mark.parametrize("backend", ["metal", "vulkan", "wgsl"])
def test_an_array_of_input_structures_has_a_place_per_field(tmp_path, backend):
    source = NESTED.replace("Inner more[2]", "Small more[2]").replace(
        "struct Input", "struct Small { float4 tint : COLOR; };\nstruct Input"
    )
    source = source.replace("input.more[1].normal", "input.more[0].tint.xyz")
    source = source.replace("input.more[1].uv[0].xyxy", "input.more[1].tint")
    if backend == "wgsl":
        # WGSL takes no arrays between stages, which NESTED has in ``uv``.
        source = source.replace("float2 uv[2]", "float2 uv")
    code = translate(tmp_path, source, backend)
    if backend == "vulkan":
        places = re.findall(r"OpDecorate %\w+ Location (\d+)", code)
        assert len(places) == len(set(places)) == 5
    else:
        assert re.search(r"tint: vec4<f32>|float4 \w*tint", code)
        assert "more_0_tint" in code and "more_1_tint" in code
