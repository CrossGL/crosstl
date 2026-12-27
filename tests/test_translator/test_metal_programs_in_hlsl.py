"""Metal forms that kept real shaders from other targets: half texels, array sizes, squared lengths, argument buffers."""

import re
import shutil
import subprocess

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
HALF_TEXELS = """
kernel void blur(texture2d<half, access::read> source [[texture(0)]], texture2d<half> sampled [[texture(1)]],
                 texture2d<half, access::write> target [[texture(2)]], sampler s [[sampler(0)]],
                 constant float* weights [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {
    half3 color(0.0);
    color += source.read(id).rgb * weights[1];
    color += sampled.sample(s, float2(id), level(0)).rgb;
    half4 other = sampled.read(id, 0) * weights[2];
    half red = -source.read(id).r * 0.5h;
    target.write(half4(color * red, 1.0h) + other, id);
}
"""
ARRAY_SIZE = """
struct Tap { int2 offset; float weight; };
constant Tap taps[] = { { {-1, 0}, 0.25f }, { {0, 0}, 0.5f }, { {1, 0}, 0.25f } };
constant float scales[] = { 1.0f, 2.0f };
constant uint TAPS = sizeof(taps) / sizeof(taps[0]);
kernel void sum(device float* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    int2 steps[][2] = { { int2(1), int2(2) } };
    float total = float(sizeof(scales)) + float(sizeof(steps));
    for (uint i = 0; i < TAPS; ++i) total += taps[i].weight;
    out[id] = total * scales[0] + float(steps[0][1].x);
}
"""
SQUARED = """
float3 next(thread float3& v) { v += 1.0f; return v; }
kernel void norms(device float3* v [[buffer(0)]], device float* out [[buffer(1)]], uint id [[thread_position_in_grid]]) {
    out[id] = length_squared(v[id]) + distance_squared(v[id], v[id + 1]);
}
"""
TEMPLATE_ARGUMENTS = """
struct Light { float4 position; float4 color; };
struct Scene { constant Light* lights [[id(0)]]; constant uint* indices [[id(1)]]; texture2d<float> noise [[id(2)]]; };
template <typename Lights, typename Indices, typename Noise>
static float4 shade(Lights lights, Indices indices, Noise noise) {
    float4 sum = noise.read(uint2(0), 0);
    for (uint i = 0; i < indices[0]; ++i) sum += lights[indices[i + 1]].color;
    return sum;
}
fragment float4 lit(constant Scene& scene [[buffer(0)]]) { return shade(scene.lights, scene.indices, scene.noise); }
"""
UNUSED = """
struct Light { float4 color; };
struct Lights { constant Light* all [[id(0)]]; };
struct Scene { Lights lights; device float* values; };
struct Kept { float4 tint; };
fragment float4 lit(constant Light* lights [[buffer(0)]], constant Kept& kept [[buffer(1)]]) {
    return lights[0].color * kept.tint;
}
"""
SAMPLER_LIMITS = """
fragment float4 lit(texture2d<float> image [[texture(0)]], float4 at [[position]]) {
    constexpr sampler smallest(filter::linear, mip_filter::linear, lod_clamp(0.0f, MAXFLOAT));
    return image.sample(smallest, at.xy);
}
"""
SOURCES = {
    "half_texels": (HALF_TEXELS, "cs_6_2", "CSMain", "comp"),
    "array_size": (ARRAY_SIZE, "cs_6_2", "CSMain", "comp"),
    "squared": (SQUARED, "cs_6_2", "CSMain", "comp"),
    "template_arguments": (TEMPLATE_ARGUMENTS, "ps_6_2", "PSMain", "frag"),
    "sampler_limits": (SAMPLER_LIMITS, "ps_6_2", "PSMain", "frag"),
    "unused": (UNUSED, "ps_6_2", "PSMain", "frag"),
}


def translate(tmp_path, source, backend):
    path = tmp_path / "shader.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def require_tool(name):
    tool = shutil.which(name)
    if tool is None:
        pytest.skip(f"{name} is not installed")
    return tool


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", SOURCES)
def test_hlsl_output_compiles(tmp_path, name):
    source, profile, entry, _stage = SOURCES[name]
    output = tmp_path / "shader.hlsl"
    output.write_text(translate(tmp_path, source, "directx"), encoding="utf-8")
    run(require_tool("dxc"), "-T", profile, "-E", entry, "-enable-16bit-types", str(output))  # fmt: skip


@pytest.mark.parametrize("name", SOURCES)
def test_glsl_output_compiles(tmp_path, name):
    source, _profile, _entry, stage = SOURCES[name]
    output = tmp_path / f"shader.{stage}"
    output.write_text(translate(tmp_path, source, "opengl"), encoding="utf-8")
    run(require_tool("glslangValidator"), str(output))


@pytest.mark.parametrize("name", SOURCES)
def test_spirv_output_is_valid(tmp_path, name):
    output = tmp_path / "shader.spvasm"
    output.write_text(translate(tmp_path, SOURCES[name][0], "vulkan"), encoding="utf-8")
    binary = tmp_path / "shader.spv"
    run(require_tool("spirv-as"), "--target-env", "vulkan1.0", str(output), "-o", str(binary))  # fmt: skip
    run(require_tool("spirv-val"), "--target-env", "vulkan1.0", str(binary))


def test_half_texels_are_half_operands(tmp_path):
    crossgl = translate(tmp_path, HALF_TEXELS, "cgl")

    assert "color += f16vec3(imageLoad(source, id).rgb) * float16(" in crossgl
    assert re.search(r"color \+= f16vec3\(texture\w*\(sampled.*\.rgb\);", crossgl)
    assert "f16vec4(texelFetch(sampled, id, 0)) * float16(" in crossgl
    assert "float16((-imageLoad(source, id).r)) * " in crossgl


def test_float_texels_are_not_converted(tmp_path):
    source = HALF_TEXELS.replace("half", "float").replace("0.5h", "0.5f")

    crossgl = translate(tmp_path, source.replace("1.0h", "1.0f"), "cgl")

    assert "color += imageLoad(source, id).rgb * " in crossgl


def test_an_initializer_gives_the_array_size(tmp_path):
    crossgl = translate(tmp_path, ARRAY_SIZE, "cgl")

    assert re.search(r"TAPS = 48 / 16;", crossgl)
    assert "float(8) + float(16)" in crossgl


def test_a_list_without_inner_braces_has_no_known_element_count(tmp_path):
    source = """
    struct Tap { float a; float b; };
    constant Tap taps[] = { 1.0f, 2.0f, 3.0f, 4.0f };
    kernel void f(device float* out [[buffer(0)]]) { out[0] = float(sizeof(taps)) + taps[1].a; }
    """
    with pytest.raises(Exception, match="element count is not a constant"):
        translate(tmp_path, source, "directx")


def test_squared_lengths_are_dot_products(tmp_path):
    hlsl = translate(tmp_path, SQUARED, "directx")

    assert hlsl.count("dot(") == 2
    assert "_squared" not in hlsl
    assert "length_squared(" in translate(tmp_path, SQUARED, "metal")


def test_an_operand_with_a_side_effect_is_not_repeated(tmp_path):
    source = SQUARED.replace(
        "out[id] = length_squared(v[id])",
        "float3 w = v[id]; out[id] = length_squared(next(w))",
    )
    hlsl = translate(tmp_path, source, "directx")

    assert len(re.findall(r"\bnext\(w\)", hlsl)) == 1
    assert "return dot(d, d);" in hlsl


def test_a_sampler_takes_the_largest_float_by_name(tmp_path):
    hlsl = translate(tmp_path, SAMPLER_LIMITS, "directx")

    assert '"lod_clamp":[0.0,3.4028234663852886e+38]' in hlsl


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan", "wgsl"])
def test_unused_structures_with_pointers_are_left_out(tmp_path, backend):
    output = translate(tmp_path, UNUSED, backend)

    assert "Scene" not in output
    assert "Lights" not in output
    assert "Kept" in output
