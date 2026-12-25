"""Resource indices that differ between the invocations of a draw, in GLSL that OpenGL and Vulkan compile.

OpenGL has neither GL_EXT_nonuniform_qualifier nor such an index. See
:mod:`crosstl.translator.semantics.opengl_nonuniform_elements` and
:mod:`crosstl.translator.codegen.glsl_nonuniform_extension`.
"""

from __future__ import annotations

import shutil
import struct
import subprocess

import pytest

import crosstl

GLSL = """#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(binding = 1) uniform sampler2D textures[SIZE];
layout(binding = 0) uniform sampler2D base;
layout(location = 0) out vec4 color;
void main() {
    int k = int(gl_FragCoord.x) & 3;
    vec2 uv = gl_FragCoord.xy / 8.0;
    VALUE
}
"""
HLSL = """
Texture2D<float> textures[SIZE] : register(t1); Texture2D<float> base : register(t0); SamplerState state : register(s0);
float4 main(float4 p : SV_Position) : SV_Target {
    int k = int(p.x) & 3;
    float2 uv = p.xy / 8.0;
    float4 color;
    VALUE
    return color;
}
"""
VERTEX = """#version 450
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }
"""
CASES = {
    "implicit": (
        "color = vec4(texture(textures[nonuniformEXT(k)], uv).x + texture(base, uv).x);"
    ),
    "bias": "color = vec4(texture(textures[nonuniformEXT(k)], uv, 1.0).x + 1.0);",
    "loop": (
        "color = vec4(1); color += textureLod(textures[nonuniformEXT(k)], uv, 0.0).x;"
    ),
    "fetch": (
        "if (texelFetch(textures[nonuniformEXT(k)], ivec2(0), 0).x > 0.0) "
        "color = vec4(texelFetch(textures[nonuniformEXT(k)], ivec2(0), 0).x + 1.0);"
    ),
    "gather": "color = textureGather(textures[nonuniformEXT(k)], uv) + 1.0;",
    "projected": (
        "color = vec4(textureProj(textures[nonuniformEXT(k)], vec3(uv, 1.0)).x + 1.0);"
    ),
}
HLSL_CASES = {
    "implicit": (
        "color = textures[NonUniformResourceIndex(k)].Sample(state, uv) + base.Sample(state, uv);"
    ),
    "level": (
        "color = 1 + textures[NonUniformResourceIndex(k)].SampleLevel(state, uv, 0);"
    ),
    "load": "color = 1 + textures[NonUniformResourceIndex(k)].Load(int3(0, 0, 0));",
}


def _translate(tmp_path, source, suffix="frag", backend="opengl"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile(tmp_path, code):
    """Compile with OpenGL's rules and with Vulkan's; returns the Vulkan module's text."""
    if shutil.which("glslangValidator") is None:
        return None
    shader, module = tmp_path / "out.frag", tmp_path / "out.spv"
    shader.write_text(code, encoding="utf-8")
    text = ""
    for arguments in ([], ["-V", "-H", "-o", str(module)]):
        result = subprocess.run(
            ["glslangValidator", *arguments, str(shader)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + code
        text = result.stdout
    return text


def _draw(code):
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(backend="egl")
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {error}")
    try:
        if context.version_code < 450:
            pytest.skip("the driver's OpenGL is older than the output's")
        program = context.program(vertex_shader=VERTEX, fragment_shader=code)
        for unit in range(5):
            value = struct.pack("<f", 1.0 if unit == 0 else 10.0 * unit)
            context.texture((1, 1), 1, value, dtype="f4").use(unit)
        target = context.framebuffer([context.texture((8, 8), 4, dtype="f4")])
        target.use()
        context.vertex_array(program, []).render(moderngl.TRIANGLES, vertices=3)
        read = struct.unpack("<256f", target.read(components=4, dtype="f4"))
    finally:
        context.release()
    return [read[4 * pixel] for pixel in range(64)]


EXPECTED = [10.0 * ((pixel & 3) + 1) + 1.0 for pixel in range(64)]


@pytest.mark.parametrize("size", ["4", ""])
@pytest.mark.parametrize("name", sorted(CASES))
def test_each_pixel_reads_its_own_texture(tmp_path, name, size):
    code = _translate(
        tmp_path, GLSL.replace("SIZE", size).replace("VALUE", CASES[name])
    )
    module = _compile(tmp_path, code)
    assert module is None or "NonUniform" in module
    assert _draw(code) == EXPECTED


@pytest.mark.parametrize("name", sorted(HLSL_CASES))
def test_each_pixel_of_an_hlsl_shader_reads_its_own_texture(tmp_path, name):
    source = HLSL.replace("SIZE", "4").replace("VALUE", HLSL_CASES[name])
    code = _translate(tmp_path, source, "hlsl")
    module = _compile(tmp_path, code)
    assert module is None or "NonUniform" in module
    assert _draw(code) == EXPECTED


METAL = """
#include <metal_stdlib>
using namespace metal;
fragment float4 pixel(float4 p [[position]], array<texture2d<float>, 4> textures [[texture(1)]],
                      sampler state [[sampler(0)]]) {
    int k = int(p.x) & 3;
    VALUE
}
"""


def test_each_pixel_of_a_metal_shader_reads_its_own_texture(tmp_path):
    value = "return 1 + textures[k].sample(state, p.xy / 8.0).x;"
    code = _translate(tmp_path, METAL.replace("VALUE", value), "metal")
    _compile(tmp_path, code)
    assert _draw(code) == EXPECTED


def test_the_counter_of_a_loop_stays_an_index(tmp_path):
    value = """float sum = k;
    for (int n = 0; n < 4; n++) sum += textures[3 - n].sample(state, p.xy / 8.0, level(0)).x;
    return sum;"""
    code = _translate(tmp_path, METAL.replace("VALUE", value), "metal")
    assert "cgl_nonuniform" not in code
    changed = value.replace(
        "return", "for (int n = 0; n < 4; n++) { n += k; VALUE } return"
    )
    read = "sum += textures[n & 3].sample(state, p.xy / 8.0, level(0)).x;"
    code = _translate(
        tmp_path, METAL.replace("VALUE", changed.replace("VALUE", read)), "metal"
    )
    assert "cgl_nonuniform_textures" in code


def test_an_implicit_sample_takes_its_gradients_before_the_loop(tmp_path):
    source = GLSL.replace("SIZE", "4").replace("VALUE", CASES["bias"])
    code = _translate(tmp_path, source)
    assert "vec2 across = (dFdx(a1) * exp2(float(1.0)));" in code
    assert "textureGrad(textures[candidate], a1, across, down)" in code


def test_an_array_without_a_length_is_read_to_its_end(tmp_path):
    source = GLSL.replace("SIZE", "").replace("VALUE", CASES["loop"])
    unmasked = source.replace("& 3", "")
    assert "candidate < textures.length()" in _translate(tmp_path, unmasked)
    # The range of the index still proves the length.
    assert "sampler2D textures[4];" in _translate(tmp_path, source)


def test_images_are_written_through_the_function(tmp_path):
    code = _translate(
        tmp_path,
        """#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(binding = 0, r32f) uniform writeonly image2D images[2];
layout(location = 0) out vec4 color;
void main() {
    int k = int(gl_FragCoord.x) & 1;
    imageStore(images[nonuniformEXT(k)], ivec2(gl_FragCoord.xy), vec4(k));
    color = vec4(1);
}
""",
    )
    assert "if ((candidate == element)) {" in code
    _compile(tmp_path, code)


def test_a_uniform_index_stays(tmp_path):
    source = GLSL.replace("SIZE", "4").replace("VALUE", CASES["loop"])
    code = _translate(tmp_path, source.replace("nonuniformEXT(k)", "k"))
    assert "cgl_nonuniform" not in code


def test_the_extension_is_asked_for_in_vulkan_alone(tmp_path):
    source = GLSL.replace("SIZE", "4").replace("VALUE", CASES["loop"])
    guarded = "#ifdef VULKAN\n#extension GL_EXT_nonuniform_qualifier : require\n#else\n"
    assert guarded in _translate(tmp_path, source)
    assert guarded in _translate(tmp_path, source, backend="gles")


def test_a_program_for_vulkan_alone_has_no_loop(tmp_path):
    code = _translate(
        tmp_path,
        """#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_ray_query : require
layout(set = 0, binding = 0) uniform accelerationStructureEXT scene;
layout(set = 0, binding = 1) uniform sampler2D textures[];
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
void main() {
    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, 0, 0xFF, vec3(0), 0.0, vec3(0, 0, 1), 10.0);
    rayQueryProceedEXT(query);
    int k = rayQueryGetIntersectionInstanceCustomIndexEXT(query, true);
    color = texture(textures[nonuniformEXT(k)], uv);
}
""",
    )
    assert "candidate" not in code
    assert "return texture(textures[nonuniformEXT(element)], a1);" in code
    if shutil.which("glslangValidator"):
        shader = tmp_path / "out.frag"
        shader.write_text(code, encoding="utf-8")
        result = subprocess.run(
            ["glslangValidator", "--target-env", "vulkan1.2", str(shader)]
            + ["-o", str(tmp_path / "out.spv")],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + code
