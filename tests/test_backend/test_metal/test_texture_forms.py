"""Texture reads of Metal whose operands or results differ from the common colour texture."""

import re

import pytest

import crosstl
from tools.coverage import validators

LANGUAGES = {"vulkan": "spirv", "directx": "hlsl", "opengl": "glsl"}

PROGRAM = """#include <metal_stdlib>
using namespace metal;
struct V {{ float4 p [[position]]; float3 uv; float2 g; uint a [[flat]]; }};
fragment float4 shade(V v [[stage_in]], {texture} t [[texture(0)]], sampler s [[sampler(0)]]) {{
  {body}
}}
"""


def translated(tmp_path, texture, body, target):
    path = tmp_path / "shade.metal"
    path.write_text(PROGRAM.format(texture=texture, body=body), encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    language = LANGUAGES.get(target, target)
    if target not in {"cgl", "metal"} and validators.available(language):
        verdict = validators.validate(language, code, "fragment")
        assert verdict.accepted, verdict.log
    return code


INTEGER_CUBES = "return float4(t.sample(s, v.uv, v.a)) + float4(t.gather(s, v.uv, v.a, component::y));"


@pytest.mark.parametrize("element", ["int", "uint"])
@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang", "wgsl"])
def test_integer_cube_arrays_take_their_cube(tmp_path, element, target):
    body = INTEGER_CUBES
    if target == "wgsl":
        # WGSL samples no integer texture.
        body = body.replace("t.sample(s, v.uv, v.a)", "0")
    translated(tmp_path, f"texturecube_array<{element}>", body, target)


def test_the_cube_is_part_of_the_coordinate(tmp_path):
    code = translated(tmp_path, "texturecube_array<int>", INTEGER_CUBES, "cgl")
    assert "texture(t, s, vec4(v.uv, v.a))" in code
    assert "textureGather(t, s, vec4(v.uv, v.a), 1)" in code


DEPTH_COORDINATES = {
    "depth2d": "v.uv.xy",
    "depth2d_array": "v.uv.xy, v.a",
    "depthcube": "v.uv",
    "depthcube_array": "v.uv, v.a",
}


@pytest.mark.parametrize("texture", sorted(DEPTH_COORDINATES))
def test_metal_clamps_the_level_of_a_depth_read(tmp_path, texture):
    place = DEPTH_COORDINATES[texture]
    code = translated(
        tmp_path,
        f"{texture}<float>",
        f"return t.sample(s, {place}, min_lod_clamp(2.0)) + t.sample(s, {place}, bias(1.0), min_lod_clamp(3.0));",
        "metal",
    )
    assert "sample_compare" not in code
    assert re.search(
        r"t\.sample\(s, .*, min_lod_clamp\(2\.0\)\), 0\.0, 0\.0, 1\.0\)\.x", code
    )
    assert re.search(
        r"bias\(1\.0\), min_lod_clamp\(3\.0\)\), 0\.0, 0\.0, 1\.0\)\.x", code
    )


def test_metal_reads_a_cube_depth_array_without_comparing(tmp_path):
    """The bias was given to ``sample_compare`` as the value to compare with, and the other forms were refused."""
    code = translated(
        tmp_path,
        "depthcube_array<float>",
        "return t.sample(s, v.uv, v.a) + t.sample(s, v.uv, v.a, bias(1.5)) + t.sample(s, v.uv, v.a, level(2.5));",
        "metal",
    )
    assert "sample_compare" not in code
    assert code.count("t.sample(s, ") == 3
    assert "bias(1.5)" in code and "level(2.5)" in code


SPARSE = """
  sparse_color<float> a = t.sparse_sample(s, v.uv.xy);
  auto c = t.sparse_sample_compare(s, v.uv.xy, v.uv.z);
  auto r = t.sparse_read(uint2(v.p.xy));
  auto g = t.sparse_gather(s, v.uv.xy);
  float4 o = g.resident() ? g.value() : float4(0);
  if (a.resident()) o.x += a.value();
  if (c.resident()) o.y += c.value();
  if (r.resident()) o.z += r.value();
  a = t.sparse_sample(s, v.uv.yx, level(1));
  return o + a.value() + t.sparse_sample(s, v.uv.xy).value();"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl"])
def test_sparse_reads_of_a_depth_texture_compile(tmp_path, target):
    body = SPARSE
    if target != "vulkan":
        # One sampler compares or does not in HLSL and GLSL.
        body = body.replace("t.sparse_sample_compare(s, v.uv.xy, v.uv.z)", "a")
        body = body.replace("auto c = a;", "auto c = t.sparse_sample(s, v.uv.xy);")
    translated(tmp_path, "depth2d<float>", body, target)


def test_the_value_of_a_sparse_depth_read_is_one_number(tmp_path):
    code = translated(tmp_path, "depth2d<float>", SPARSE, "cgl")
    assert "vec4 crosstl_sparse_a_value;" in code
    assert "float crosstl_sparse_c_value;" in code
    assert "o.x += crosstl_sparse_a_value.x;" in code
    assert "o.y += crosstl_sparse_c_value;" in code
    metal = translated(tmp_path, "depth2d<float>", SPARSE, "metal")
    assert "crosstl_depth_texture_residency(t.sparse_sample(s, v.uv.xy)" in metal
    assert "crosstl_texture_residency(t.sparse_gather(s, v.uv.xy)" in metal


SLANG_FORMS = {
    "level of a layer": (
        "texture2d_array<float>",
        "return t.calculate_clamped_lod(s, v.g) + t.calculate_unclamped_lod(s, v.g);",
    ),
    "level of a cube in an array": (
        "texturecube_array<float>",
        "return t.calculate_clamped_lod(s, v.uv);",
    ),
    "integer texel with an offset": (
        "texture2d<uint>",
        "return float4(t.sample(s, v.g, int2(1, -1)) + t.sample(s, v.g, level(1), int2(1)));",
    ),
    "comparison with a gradient and an offset": (
        "depth2d<float>",
        "return t.sample_compare(s, v.g, v.uv.z, gradient2d(dfdx(v.g), dfdy(v.g)), int2(1, -1));",
    ),
}


@pytest.mark.parametrize("form", sorted(SLANG_FORMS))
def test_slang_accepts(tmp_path, form):
    translated(tmp_path, *SLANG_FORMS[form], "slang")
