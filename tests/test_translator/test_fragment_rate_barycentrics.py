"""Barycentric, shading-rate and fragment-size inputs read by name, and the shading-rate flags."""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.metal_varyings import (
    MetalVaryingLinkError,
    varying_user_key,
)
from crosstl.translator.semantics.builtin_values import BuiltinValueUnsupportedError
from crosstl.translator.semantics.shading_rate_flags import SHADING_RATE_FLAGS
from tests.conformance import native, toolchains
from tests.test_translator.test_memory_pointers import _vulkan_runtime


def _translate(tmp_path, source, backend, suffix=".frag"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile_metal(tmp_path, code):
    if shutil.which("xcrun") is None:
        return
    source = tmp_path / "out.metal"
    source.write_text(code)
    result = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(source),
            "-o",
            str(tmp_path / "out.air"),
        ],
        capture_output=True,
        text=True,
    )
    if "unable to find utility" in result.stderr:
        return
    assert result.returncode == 0, result.stderr


def _barycentric(name):
    return f"""#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) in vec3 inColor;
layout(location = 0) out vec4 outColor;
float edge() {{ return min({name}.x, min({name}.y, {name}.z)); }}
void main() {{
    outColor = vec4(inColor * {name}, edge());
}}
"""


@pytest.mark.parametrize(
    ("name", "metal", "hlsl"),
    [
        (
            "gl_BaryCoordEXT",
            r"\[\[barycentric_coord\]\]",
            r"float3 \w+\s*:\s*SV_Barycentrics,|SV_Barycentrics\)",
        ),
        (
            "gl_BaryCoordNoPerspEXT",
            r"\[\[barycentric_coord\]\] \[\[center_no_perspective\]\]",
            r"noperspective float3 \w+\s*:\s*SV_Barycentrics1",
        ),
    ],
)
def test_barycentric_reads_become_entry_parameters(tmp_path, name, metal, hlsl):
    source = _barycentric(name)
    metal_code = _translate(tmp_path, source, "metal")
    assert not re.search(rf"\b{name}\b", metal_code), metal_code
    assert re.search(metal, metal_code), metal_code
    _compile_metal(tmp_path, metal_code)
    hlsl_code = _translate(tmp_path, source, "directx")
    assert not re.search(rf"\b{name}\b", hlsl_code), hlsl_code
    assert re.search(hlsl, hlsl_code), hlsl_code


BOTH = """#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) out vec4 outColor;
void main() { outColor = vec4(gl_BaryCoordEXT + gl_BaryCoordNoPerspEXT, 1.0); }
"""


def test_both_barycentric_interpolations_take_two_hlsl_indices(tmp_path):
    code = _translate(tmp_path, BOTH, "directx")
    assert re.search(r"float3 \w+\s*:\s*SV_Barycentrics,", code), code
    assert re.search(r"noperspective float3 \w+\s*:\s*SV_Barycentrics1\)", code), code


def _tool(name, *arguments):
    tool = toolchains.tool(name)
    if not tool.available:
        pytest.skip(tool.reason)
    run = subprocess.run(
        [*map(str, tool.command), *map(str, arguments)], capture_output=True, text=True
    )
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("target", ["metal", "wgsl"])
def test_linear_weights_follow_from_the_perspective_ones(tmp_path, target):
    """Metal and naga give a fragment shader one of the two barycentric inputs."""
    code = _translate(tmp_path, BOTH, target)
    kind = "float3" if target == "metal" else "vec3<f32>"
    taken = "[[barycentric_coord]]" if target == "metal" else "@builtin(barycentric)"
    assert code.count(taken) == 1
    assert "no_perspective" not in code
    position = r"\w+\.w" if target == "metal" else r"[\w.]+\.w"
    assert re.search(
        (
            rf"{re.escape(kind)} = crossgl_linear_barycentrics\(\w+, {position}\)"
            if target == "wgsl"
            else rf"{kind} \w+ = crossgl_linear_barycentrics\(\w+, {position}\)"
        ),
        code,
    ), code
    if target == "metal":
        _compile_metal(tmp_path, code)
    else:
        (tmp_path / "out.wgsl").write_text(code)
        _tool("naga", tmp_path / "out.wgsl", tmp_path / "out.spv")


def test_linear_weights_read_in_a_function(tmp_path):
    source = """#version 450
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) out vec4 outColor;
float edge() { return min(gl_BaryCoordNoPerspEXT.x, gl_BaryCoordEXT.y); }
void main() { outColor = vec4(edge()); }
"""
    code = _translate(tmp_path, source, "metal")
    called = r"min\(crossgl_linear_barycentrics\((\w+), \w+\.w\)\.x, \1\.y\)"
    assert re.search(called, code), code
    _compile_metal(tmp_path, code)


WEIGHTS_VERTEX = """#version 450
layout(location = 0) out vec3 weights;
layout(location = 1) noperspective out vec3 linear_weights;
void main() {
    int corner = gl_VertexIndex % 6;
    float w = float[](1.0, 3.5, 0.25, 2.0, 0.5, 5.0)[corner];
    vec2 p = vec2[](vec2(-1), vec2(1, -1), vec2(-1, 1), vec2(1), vec2(-1, 1), vec2(1, -1))[corner];
    weights = vec3(corner % 3 == 0, corner % 3 == 1, corner % 3 == 2);
    linear_weights = weights;
    gl_Position = vec4(p * w, 0.5 * w, w);
}
"""


def test_computed_linear_weights_have_the_right_values(tmp_path, monkeypatch):
    """Draw with the function that Metal output has, next to weights that the rasterizer interpolates linearly."""
    runtime = _vulkan_runtime()
    if runtime is None:
        pytest.skip("needs a host Vulkan driver")
    for name, value in runtime.items():
        monkeypatch.setenv(name, value)
    code = _translate(tmp_path, BOTH, "metal")
    function = re.search(r"float3 crossgl_linear_barycentrics\(.*?\n}\n", code, re.S)[0]
    for old, new in (("float3", "vec3"), ("dfdx", "dFdx"), ("dfdy", "dFdy")):
        function = function.replace(old, new)
    shaders = {
        "vert": WEIGHTS_VERTEX,
        "frag": (
            f"""#version 450
layout(location = 0) in vec3 weights;
layout(location = 1) noperspective in vec3 linear_weights;
layout(location = 0) out vec4 color;
{function}
void main() {{
    vec3 found = crossgl_linear_barycentrics(weights, gl_FragCoord.w);
    color = vec4(found - linear_weights, distance(weights, linear_weights));
}}
"""
        ),
    }
    for stage, text in shaders.items():
        (tmp_path / f"draw.{stage}").write_text(text)
        _tool(
            "glslangValidator",
            "-V",
            tmp_path / f"draw.{stage}",
            "-o",
            tmp_path / f"{stage}.spv",
        )
    native.execute_vulkan_draw(
        {
            "directory": tmp_path,
            "vertex": tmp_path / "vert.spv",
            "binary": tmp_path / "frag.spv",
            "entry": "main",
            "colors": 1,
            "runtime": "vulkan",
        }
    )
    pixels = list(
        struct.iter_unpack("<4f", (tmp_path / "pixels.bin").read_bytes()[:256])
    )
    assert len(pixels) == 16
    assert max(abs(value) for pixel in pixels for value in pixel[:3]) < 1e-5
    # The perspective is strong enough to tell the two apart.
    assert min(pixel[3] for pixel in pixels) > 0.1


SHADING_RATE = """#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) out vec4 outColor;
void main() {
    int h = (gl_ShadingRateEXT & gl_ShadingRateFlag4HorizontalPixelsEXT) != 0 ? 4 : 1;
    int v = (gl_ShadingRateEXT & gl_ShadingRateFlag2VerticalPixelsEXT) != 0 ? 2 : 1;
    outColor = vec4(float(h), float(v), 0.0, 1.0);
}
"""


def test_shading_rate_reads_and_flags_reach_hlsl(tmp_path):
    code = _translate(tmp_path, SHADING_RATE, "directx")
    assert re.search(r"uint \w+\s*:\s*SV_ShadingRate", code), code
    assert not re.search(r"\bgl_ShadingRate", code), code
    # D3D12_SHADING_RATE encodes log2(width) << 2 | log2(height), the bits of the GLSL flags.
    assert re.search(r"& 8\)", code) and re.search(r"& 1\)", code), code


RATE_ASSEMBLY = """
OpCapability Shader
OpCapability FragmentShadingRateKHR
OpExtension "SPV_KHR_fragment_shading_rate"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %rate %out
OpExecutionMode %main OriginUpperLeft
OpDecorate %rate BuiltIn ShadingRateKHR
OpDecorate %rate Flat
OpDecorate %out Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u = OpTypeInt 32 0
%inptr = OpTypePointer Input %u
%outptr = OpTypePointer Output %u
%rate = OpVariable %inptr Input
%out = OpVariable %outptr Output
%main = OpFunction %void None %fn
%b = OpLabel
%value = OpLoad %u %rate
OpStore %out %value
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize("target", ["metal", "wgsl"])
@pytest.mark.parametrize(
    "suffix,source",
    [
        (".frag", SHADING_RATE),
        (
            ".ps.hlsl",
            "uint PSMain(uint rate : SV_ShadingRate) : SV_Target0 { return rate; }",
        ),
        (".spvasm", RATE_ASSEMBLY),
    ],
)
def test_a_target_without_shading_rates_shades_each_pixel(
    tmp_path, suffix, source, target
):
    """Metal and WebGPU run a fragment function for every pixel of the render target: a rate of 1x1, which is 0."""
    code = _translate(tmp_path, source, target, suffix)
    assert "ShadingRate" not in code
    if suffix == ".frag":
        assert "(0 & 8) != 0" in code.replace("i32(0)", "0"), code
    if target == "metal":
        _compile_metal(tmp_path, code)
    else:
        (tmp_path / "out.wgsl").write_text(code)
        _tool("naga", tmp_path / "out.wgsl", tmp_path / "out.spv")


RATE_IN_A_STRUCTURE = """
struct Input { float4 position : SV_Position; uint rate : SV_ShadingRate; float2 uv : TEXCOORD0; };
float shade(Input input) { return input.uv.x * input.rate; }
float4 PSMain(Input input) : SV_Target0 { return shade(input) + input.rate; }
"""


def test_shading_rate_in_an_input_structure(tmp_path):
    code = _translate(tmp_path, RATE_IN_A_STRUCTURE, "metal", ".ps.hlsl")
    taken = re.search(r"struct (\w+) \{([^}]*\[\[position\]\][^}]*)\};", code)
    assert "rate" not in taken[2] and "uv" in taken[2], code
    assert re.search(rf"{taken[1]} (\w+) \[\[stage_in\]\]", code), code
    assert "input.rate = uint(0);" in code
    assert re.search(r"input\.uv = \w+\.uv;", code), code
    _compile_metal(tmp_path, code)


def test_a_rate_that_a_vertex_shader_asks_for_is_refused_on_metal(tmp_path):
    source = """
    struct Varyings { float4 position : SV_Position; nointerpolation uint rate : SV_ShadingRate; };
    Varyings VSMain(float4 p : POSITION) { Varyings o; o.position = p; o.rate = 5; return o; }
    float4 PSMain(Varyings v) : SV_Target0 { return v.rate; }
    """
    with pytest.raises(BuiltinValueUnsupportedError, match="SV_ShadingRate"):
        _translate(tmp_path, source, "metal", ".hlsl")


DENSITY = """#version 450
#extension GL_EXT_fragment_invocation_density : require
layout(location = 0) out vec4 outColor;
float area() { return float(gl_FragSizeEXT.x * gl_FragSizeEXT.y); }
void main() { outColor = vec4(area(), float(gl_FragInvocationCountEXT), %s, 1.0); }
"""


@pytest.mark.parametrize("target", ["metal", "wgsl", "webgl"])
def test_a_fragment_covers_one_pixel(tmp_path, target):
    code = _translate(tmp_path, DENSITY % "0.0", target)
    assert "gl_Frag" not in code.replace("gl_FragCoord", ""), code
    assert re.search(r"(?:int2|vec2<i32>|ivec2)\(1(?:, 1)?\)", code), code
    if target == "metal":
        _compile_metal(tmp_path, code)
    elif target == "wgsl":
        (tmp_path / "out.wgsl").write_text(code)
        _tool("naga", tmp_path / "out.wgsl", tmp_path / "out.spv")


def test_a_fragment_function_for_each_sample_runs_that_often(tmp_path):
    code = _translate(tmp_path, DENSITY % "float(gl_SampleID)", "metal")
    assert "float(int(get_num_samples()))" in code, code
    _compile_metal(tmp_path, code)


def test_a_variable_with_the_name_of_the_rate_keeps_its_value(tmp_path):
    source = """shader Own { fragment {
        vec4 main(vec2 uv @TEXCOORD0) @gl_FragColor {
            float gl_ShadingRateEXT = uv.x;
            return vec4(gl_ShadingRateEXT);
        }
    } }"""
    code = _translate(tmp_path, source, "metal", ".cgl")
    assert re.search(r"float (\w+) = uv\.x;\s*return float4\(\1\);", code), code


@pytest.mark.parametrize(
    "key,expected", [({"location": 3}, "locn3"), ({"user_name": "rate"}, "rate")]
)
def test_rate_is_not_an_interpolated_value(key, expected):
    with pytest.raises(MetalVaryingLinkError, match="shading rate"):
        varying_user_key("sv_ShadingRate", **key)
    assert varying_user_key("ShadingRate", **key) == expected


def test_host_provided_rate_uses_pixel_coordinates_on_metal(tmp_path):
    source = """
    Texture2D<uint> rates : register(t0);
    uint PSMain(float4 pos : SV_Position) : SV_Target0 {
        return rates.Load(int3(pos.xy, 0));
    }
    """
    code = _translate(tmp_path, source, "metal", ".ps.hlsl")
    assert "pos [[position]]" in code
    assert "texture2d<uint> rates [[texture(0)]]" in code
    assert "rates.read(" in code and "pos.xy" in code
    _compile_metal(tmp_path, code)


def test_shading_rate_flags_keep_their_glsl_names(tmp_path):
    code = _translate(tmp_path, SHADING_RATE, "opengl")
    assert "gl_ShadingRateFlag4HorizontalPixelsEXT" in code


def test_shading_rate_flag_values_match_the_extension():
    assert SHADING_RATE_FLAGS == {
        "gl_ShadingRateFlag2VerticalPixelsEXT": 1,
        "gl_ShadingRateFlag4VerticalPixelsEXT": 2,
        "gl_ShadingRateFlag2HorizontalPixelsEXT": 4,
        "gl_ShadingRateFlag4HorizontalPixelsEXT": 8,
    }
