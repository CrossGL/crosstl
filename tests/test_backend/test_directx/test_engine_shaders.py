"""HLSL written the way Unity and Unreal Engine write it: entry points, ray tracing structures and conversions."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

UNITY = """{pragmas}
struct appdata {{ float4 vertex : POSITION; float2 uv : TEXCOORD0; uint mode : MODE; }};
struct v2f {{ float2 uv : TEXCOORD0; float4 vertex : SV_POSITION; nointerpolation uint mode : MODE; }};
cbuffer C : register(b0) {{ float4x4 MVP; }};
v2f vert(appdata v) {{ v2f o; o.vertex = mul(MVP, v.vertex); o.uv = v.uv; o.mode = v.mode; return o; }}
{result} frag(v2f i){semantic} {{ {body} }}"""

COLOUR = {"result": "float4", "semantic": " : SV_Target", "body": "return i.uv.xyxy;"}
DEPTH = {"result": "void", "semantic": "", "body": ""}

UNREAL = """struct Out {{ float4 Color : SV_Target0; float Weight : SV_Target1; }};
{helper}
void MainVS(float4 InPosition : ATTRIBUTE0, out float4 UVAndScreenPos : TEXCOORD0, out float4 Position : SV_POSITION) {{
    Position = InPosition; UVAndScreenPos = InPosition.xyxy; }}
Out MainPS(noperspective float4 UVAndScreenPos : TEXCOORD0, float4 SvPosition : SV_POSITION, nointerpolation uint Mode : MODE) {{
    Out Result; Result.Color = UVAndScreenPos; Result.Weight = Mode; return Result; }}"""


def _translated(tmp_path, source, target="cgl"):
    path = tmp_path / "engine.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def _stages(code):
    """The stage of each entry point in CrossGL text."""
    return {
        name: stage
        for stage, name in re.findall(
            r"^ *(vertex|fragment) \{\n *\S+ (\w+)\(", code, re.MULTILINE
        )
    }


@pytest.mark.parametrize("fragment", [COLOUR, DEPTH], ids=["colour", "depth"])
def test_unity_names_its_entry_points(tmp_path, fragment):
    pragmas = "#pragma target 4.5\n#pragma vertex vert\n#pragma fragment frag"
    code = _translated(tmp_path, UNITY.format(pragmas=pragmas, **fragment))
    assert _stages(code) == {"vert": "vertex", "frag": "fragment"}


@pytest.mark.parametrize(
    "target, language",
    [("directx", "hlsl"), ("slang", "slang"), ("wgsl", "wgsl"), ("metal", None)],
)
def test_functions_whose_interface_is_whole_are_entry_points(
    tmp_path, target, language
):
    source = UNITY.format(pragmas="", **COLOUR)
    assert _stages(_translated(tmp_path, source)) == {
        "vert": "vertex",
        "frag": "fragment",
    }
    code = _translated(tmp_path, source, target)
    if target == "metal":
        # MODE is no Metal attribute: the two stages are linked by its name.
        assert len(re.findall(r"uint mode \[\[user\(MODE0\)\]\]", code)) == 1
        assert "vertex v2f" in code and "fragment float4" in code
        return
    if validators.missing(language):
        pytest.skip(f"no {language} compiler")
    for stage in ("vertex", "fragment"):
        result = validators.validate(language, code, stage)
        assert result.accepted, f"{result.log}\n{code}"


def test_unreal_entry_points_have_names_that_end_in_their_stage(tmp_path):
    code = _translated(tmp_path, UNREAL.format(helper=""))
    assert _stages(code) == {"MainVS": "vertex", "MainPS": "fragment"}


@pytest.mark.parametrize(
    "helper",
    [
        "Out make(float4 c) { Out o; o.Color = c; o.Weight = 1; return o; }",
        "void change(inout Out o) { o.Weight += 1; }",
        "Out none() { return (Out)0; }",
        "template <typename T> Out any(T c : COLOR) { Out o; o.Color = c; o.Weight = 1; return o; }",
    ],
    ids=["no-semantic", "inout", "no-parameter", "template"],
)
def test_helpers_are_no_entry_points(tmp_path, helper):
    code = _translated(tmp_path, UNREAL.format(helper=helper))
    assert _stages(code) == {"MainVS": "vertex", "MainPS": "fragment"}


@pytest.mark.parametrize("dropping", ["clip(uv.x - 0.5);", "if (uv.x < 0.5) discard;"])
def test_a_function_that_only_drops_pixels_is_a_pixel_entry_point(tmp_path, dropping):
    alpha = f"void alphaTest(float2 uv : TEXCOORD0) {{ {dropping} }}"
    assert _stages(_translated(tmp_path, alpha)) == {"alphaTest": "fragment"}


def test_a_function_that_another_one_calls_is_no_entry_point(tmp_path):
    source = UNITY.format(pragmas="", **COLOUR) + (
        "\nstruct v2f2 { v2f base; float3 n : NORMAL; };"
        "\nv2f2 vertMore(appdata v) { v2f2 o; o.base = vert(v); o.n = 1; return o; }"
    )
    assert _stages(_translated(tmp_path, source)) == {
        "vertMore": "vertex",
        "frag": "fragment",
    }


RAYS = """struct Payload { float3 Colour : COLOR0; bool Hit; };
struct FRayIntersectionAttributes { float2 Barycentrics : SV_Barycentrics; };
RaytracingAccelerationStructure Scene : register(t0);
[shader("closesthit")] void Hit(inout Payload p, in FRayIntersectionAttributes a) {
    RayDesc r; r.Origin = WorldRayOrigin(); r.Direction = float3(0, 1, 0); r.TMin = 0.01; r.TMax = 1000;
    Payload s = (Payload)0;
    TraceRay(Scene, RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, ~0, 0, 1, 1, r, s);
    p.Colour = float3(a.Barycentrics, s.Hit); p.Hit = true;
}"""


@pytest.mark.parametrize(
    "target, language",
    [
        ("directx", "hlsl"),
        ("vulkan", "spirv"),
        ("opengl", "glsl"),
        ("slang", "slang"),
    ],
)
def test_semantics_of_ray_payloads_and_attributes_mean_nothing(
    tmp_path, target, language
):
    code = _translated(tmp_path, RAYS, target)
    assert "arycentrics :" not in code and "BaryCoord" not in code
    if validators.missing(language):
        pytest.skip(f"no {language} compiler")
    result = validators.validate(language, code, "closest-hit")
    assert result.accepted, f"{result.log}\n{code}"


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
def test_half_floats_of_byte_buffers(tmp_path, target):
    source = """ByteAddressBuffer pages : register(t0); RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)] void main() {
    o[0] = f16tof32(pages.Load(4)); o[1] = f16tof32(pages.Load2(4)).y; o[2] = asfloat(pages.Load(0)) * 2;
}"""
    buffers = [("I", [0x3FC00000, 0x3C00, 0xC100, 0]), ("f", [0.0] * 3)]
    result = kernel_values(tmp_path, source, target, buffers, 1, suffix=".hlsl")
    assert result[1] == [1.0, -2.5, 3.0]


@pytest.mark.parametrize(
    "written, kept",
    [
        ("linear centroid", "centroid"),
        ("linear noperspective", "noperspective"),
        ("linear sample", "sample"),
        ("linear", "linear"),
    ],
)
def test_slang_has_one_interpolation_modifier(tmp_path, written, kept):
    source = f"float4 main({written} float2 uv : TEXCOORD0) : SV_Target {{ return uv.xyxy; }}"
    code = _translated(tmp_path, source, "slang")
    assert re.search(rf"[(,] *{kept} float2 uv", code), code
    if validators.missing("slang"):
        pytest.skip("no Slang compiler")
    result = validators.validate("slang", code, "fragment")
    assert result.accepted, f"{result.log}\n{code}"


@pytest.mark.parametrize(
    "placement, evaluation",
    [
        ("centroid", "EvaluateAttributeAtCentroid"),
        ("sample", "EvaluateAttributeAtSample"),
    ],
)
def test_slang_evaluates_noperspective_fragment_inputs(tmp_path, placement, evaluation):
    source = (
        f"float4 main(noperspective {placement} float2 uv : TEXCOORD0) : SV_Target "
        "{ return uv.xyxy; }"
    )
    code = _translated(tmp_path, source, "slang")
    assert "main(noperspective float2 uv" in code
    assert f"uv = {evaluation}(uv" in code
    assert code.index(evaluation) < code.index("return uv.xyxy;")
    if placement == "sample":
        assert "SV_SampleIndex" in code
        assert re.search(r"EvaluateAttributeAtSample\(uv, [^;]*gl_SampleID", code)
    if validators.missing("slang"):
        pytest.skip("no Slang compiler")
    result = validators.validate("slang", code, "fragment")
    assert result.accepted, f"{result.log}\n{code}"
