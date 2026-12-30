"""GLSL 4.60 section 8.9: texture functions on the sampler types that few shaders use."""

import re

import pytest

import crosstl
from crosstl.translator.refusals import WGSLRefusal
from tools.coverage import validators

LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "slang": "slang",
    "vulkan": "spirv",
    "wgsl": "wgsl",
}


def translate(tmp_path, sampler, expression, target):
    path = tmp_path / "program.frag"
    path.write_text(f"""#version 460
layout(binding = 0) uniform {sampler} s;
layout(location = 0) in vec4 uv;
layout(location = 0) out vec4 color;
const ivec2 around[4] = ivec2[4](ivec2(0, 1), ivec2(1, 0), ivec2(-1, 2), ivec2(3, 1));
void main() {{ color = vec4({expression}); }}
""")
    code = crosstl.translate(str(path), target, format_output=False)
    language = LANGUAGES.get(target)
    if language and validators.available(language):
        verdict = validators.validate(language, code, "fragment")
        assert verdict.accepted, verdict.log
    return " ".join(code.split())


# Section 8.9.1: the coordinate of textureQueryLod has no array layer.
@pytest.mark.parametrize("target", [*LANGUAGES, "metal"])
@pytest.mark.parametrize(
    "sampler, coordinate",
    [
        ("sampler2DArray", "uv.xy"),
        ("isampler2DArray", "uv.xy"),
        ("sampler2DShadow", "uv.xy"),
        ("sampler2DArrayShadow", "uv.xy"),
        ("samplerCubeArray", "uv.xyz"),
        ("samplerCubeShadow", "uv.xyz"),
        ("samplerCubeArrayShadow", "uv.xyz"),
    ],
)
def test_texture_query_lod_takes_no_layer(tmp_path, sampler, coordinate, target):
    query = f"textureQueryLod(s, {coordinate}), 0, 0"
    code = translate(tmp_path, sampler, query, target)
    if target in ("directx", "slang"):
        assert "CalculateLevelOfDetail" in code


def test_texture_query_lod_drops_the_layer_of_a_crossgl_coordinate(tmp_path):
    path = tmp_path / "program.cgl"
    path.write_text(
        "shader main { sampler2DArray a; samplerCubeArray c; fragment { vec4 main(vec4 uv @TEXCOORD0) @gl_FragColor "
        "{ return vec4(textureQueryLod(a, uv.xyz), textureQueryLod(c, uv)); } } }"
    )
    expected = {
        "directx": "a.CalculateLevelOfDetail(aSampler, (uv.xyz).xy)",
        "metal": "a.calculate_clamped_lod(aSampler, (uv.xyz).xy)",
        "opengl": "textureQueryLod(c, uv.xyz)",
        "slang": "c.CalculateLevelOfDetail((uv).xyz)",
    }
    for target, call in expected.items():
        code = crosstl.translate(str(path), target, format_output=False)
        plain = code.replace("(uv.xyz).xy", "uv.xyz.xy").replace("(uv)", "uv")
        wanted = call.replace("(uv.xyz).xy", "uv.xyz.xy").replace("(uv)", "uv")
        assert wanted in plain, code


@pytest.mark.parametrize("target", LANGUAGES)
@pytest.mark.parametrize(
    "sampler, lookup",
    [
        ("sampler1DShadow", "textureOffset(s, uv.xyz, 1)"),
        ("sampler1DShadow", "textureProj(s, uv)"),
        ("sampler1DShadow", "textureProjOffset(s, uv, 1)"),
        ("sampler1DArrayShadow", "textureOffset(s, uv.xyz, 1)"),
        ("sampler2DRectShadow", "textureSize(s), uv.x, 1"),
    ],
)
def test_lookups_of_rare_shadow_samplers(tmp_path, sampler, lookup, target):
    translate(tmp_path, sampler, lookup, target)


@pytest.mark.parametrize("form", ["Grad", "GradOffset", "Lod", "LodOffset", ""])
@pytest.mark.parametrize("target", ["directx", "opengl", "slang"])
def test_projected_and_gradient_lookups(tmp_path, form, target):
    level = {"Grad": ", dFdx(uv.xy), dFdy(uv.xy)", "Lod": ", 1.0"}.get(form[:4], "")
    level = level or {"Lod": ", 1.0"}.get(form[:3], "")
    offset = ", ivec2(1, 2)" if form.endswith("Offset") else ""
    code = translate(
        tmp_path, "usampler2D", f"textureProj{form}(s, uv{level}{offset})", target
    )
    if target == "slang":
        assert "uv.xy / " in code
    if form.startswith("Grad"):
        code = translate(
            tmp_path,
            "sampler2DShadow",
            f"texture{form}(s, uv.xyz{level}{offset})",
            target,
        )
        if target == "slang":
            assert "s.SampleCmpGrad(" in code


@pytest.mark.parametrize("sampler", ["sampler2D", "usampler2DArray", "sampler2DRect"])
def test_wgsl_gathers_with_offsets_of_a_constant_array(tmp_path, sampler):
    coordinate = "uv.xyz" if "Array" in sampler else "uv.xy"
    code = translate(
        tmp_path, sampler, f"textureGatherOffsets(s, {coordinate}, around, 1)", "wgsl"
    )
    assert "vec2<i32>(-1, 2)).w" in code


@pytest.mark.parametrize(
    "lookup", ["textureOffset(s, uv.x, 1)", "textureLodOffset(s, uv.x, 1.0, 1)"]
)
def test_wgsl_refuses_an_offset_on_a_1d_texture(tmp_path, lookup):
    with pytest.raises(WGSLRefusal, match="offset on a 1D texture"):
        translate(tmp_path, "sampler1D", lookup, "wgsl")


def test_slang_reads_the_size_of_a_texture_into_floats(tmp_path):
    path = tmp_path / "program.hlsl"
    path.write_text(
        "Texture1D<float4> t; RWStructuredBuffer<float> o;\n"
        "[numthreads(1, 1, 1)] void main() { float w, l; t.GetDimensions(0, w, l); o[0] = w / l; }\n"
    )
    code = crosstl.translate(str(path), "slang", format_output=False)
    assert "float(" in code
    if validators.available("slang"):
        verdict = validators.validate("slang", code, "compute")
        assert verdict.accepted, verdict.log


def test_slang_keeps_the_type_of_a_texture_read_inside_an_expression(tmp_path):
    """Integer texels and sizes are divided as integers, then converted to the floats that take them."""
    path = tmp_path / "program.hlsl"
    path.write_text(
        "Texture2D<int4> t; SamplerState s; ByteAddressBuffer raw; RWStructuredBuffer<float4> o;\n"
        "[numthreads(1, 1, 1)] void main() {\n"
        "    float4 a = t.Load(int3(0, 0, 0)) / 2;\n"
        "    float4 b = t.Gather(s, float2(0, 0));\n"
        "    float c = raw.Load(4);\n"
        "    float d = raw.Load(8) / 3;\n"
        "    o[0] = a + b + c + d;\n}\n"
    )
    code = crosstl.translate(str(path), "slang", format_output=False)
    assert "float4 a = t.Load(int3(int2(0, 0), 0)) / 2;" in code
    assert "float c = raw.Load(4);" in code
    assert "float d = raw.Load(8) / 3;" in code
    path = tmp_path / "size.cgl"
    path.write_text(
        "shader Sizes { sampler2D t; compute { void main() { vec2 half_size = textureSize(t, 0) / 2; } } }"
    )
    size = crosstl.translate(str(path), "slang", format_output=False)
    assert "float2 half_size = cgl_textureSize_sampler2D(t, 0) / 2;" in size
    if validators.available("slang"):
        for text in (code, size):
            verdict = validators.validate("slang", text, "compute")
            assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan", "wgsl"])
def test_the_counts_of_a_texture_are_integers_inside_an_expression(tmp_path, target):
    path = tmp_path / "program.cgl"
    path.write_text(
        "shader Counts { sampler2D t; buffer float* o; compute { void main() {\n"
        "    float half_count = textureQueryLevels(t) / 2;\n"
        "    float other = o[1] > 0.0 ? textureQueryLevels(t) / 2 : textureSize(t, 0).x / 2;\n"
        "    o[0] = half_count + other;\n} } }"
    )
    code = crosstl.translate(str(path), target, format_output=False)
    assert not re.search(r"(?:float|f32)\([^()/]*(?:\([^()]*\))*[^()/]*\) / 2", code)
    language = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}.get(
        target, target
    )
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log
