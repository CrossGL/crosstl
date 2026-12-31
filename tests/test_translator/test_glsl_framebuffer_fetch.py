"""Metal fragment functions that read colour attachments, in OpenGL and GLSL ES output.

See :mod:`crosstl.translator.codegen.glsl_framebuffer_fetch`.
"""

from __future__ import annotations

import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused
from crosstl.translator.semantics.colour_attachment_inputs import (
    ColourAttachmentInputUnsupportedError,
)

EXTENSION = "GL_EXT_shader_framebuffer_fetch"
HEADER = """#include <metal_stdlib>
using namespace metal;
struct Varyings { float4 position [[position]]; };
"""
# Attachment 0 is read and written, 1 and 3 are read only.
SINGLE_PASS = HEADER + """struct GBuffer {
    float4 lighting [[color(0)]];
    half4 albedo [[color(1)]];
    float depth [[color(3)]];
};
struct Lighting { float4 lighting [[color(0)]]; };
float4 lit(GBuffer pixel) { return pixel.lighting + float4(pixel.albedo) * pixel.depth; }
fragment Lighting light(Varyings in [[stage_in]], GBuffer pixel) {
    Lighting out;
    out.lighting = lit(pixel);
    return out;
}
"""
DIRECT = (
    HEADER + """fragment TYPE blend(Varyings in [[stage_in]], TYPE below [[color(0)]]) {
    return below + below;
}
"""
)
VERTEX = """#version 450
void main() {
    int corner = gl_VertexID % 3;
    gl_Position = vec4(corner == 1 ? 3 : -1, corner == 2 ? 3 : -1, 0, 1);
}
"""


def _translate(tmp_path, source, backend="opengl"):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _glslang(tmp_path, code, *arguments):
    if shutil.which("glslangValidator") is None:
        return
    artifact = tmp_path / "out.frag"
    artifact.write_text(code)
    result = subprocess.run(
        ["glslangValidator", *arguments, str(artifact)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout


def test_the_driver_chooses_between_framebuffer_fetch_and_a_texture(tmp_path):
    code = _translate(tmp_path, SINGLE_PASS)
    fetched, sampled = code.split("#else", 1)
    assert f"#ifdef {EXTENSION}\n#extension {EXTENSION} : require\n" in fetched
    assert "#define CROSSGL_COLOR_INPUT_0 lighting\n" in fetched
    assert "glTextureBarrier" in sampled
    assert "layout(location = 0) CROSSGL_COLOR_OUTPUT vec4 lighting;" in code
    assert "layout(location = 3) inout vec4 cgl_color_input_3;" in code
    assert "attachment 1, 3 off" in code
    assert "pixel.depth = CROSSGL_COLOR_INPUT_3.x;" in code
    # glslang has no desktop framebuffer fetch, so it compiles the texture read.
    _glslang(tmp_path, code)


@pytest.mark.parametrize("fetch", [True, False])
def test_a_draw_reads_what_the_attachments_hold(tmp_path, fetch):
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(backend="egl")
    except Exception as error:
        pytest.skip(f"no OpenGL context: {error}")
    try:
        if context.version_code < 450:
            pytest.skip("the driver's OpenGL is older than 4.5")
        if fetch and EXTENSION not in context.extensions:
            pytest.skip("the driver has no framebuffer fetch")
        code = _translate(tmp_path, SINGLE_PASS)
        if not fetch:
            code = code.replace(EXTENSION, "GL_CROSSTL_no_such_extension")
        program = context.program(vertex_shader=VERTEX, fragment_shader=code)
        contents = [(1.0, 2.0, 3.0, 4.0), (0.5, 0.25, 2.0, 1.0), (9.0,) * 4, (2.0,)]
        attachments = [
            context.texture((1, 1), len(v), struct.pack(f"{len(v)}f", *v), dtype="f4")
            for v in contents
        ]
        framebuffer = context.framebuffer(attachments)
        framebuffer.color_mask = ((True,) * 4,) + ((False,) * 4,) * 3
        framebuffer.use()
        if not fetch:
            for unit, location in enumerate((0, 1, 3)):
                program[f"cgl_color_input_{location}"].value = unit
                attachments[location].use(unit)
        # Framebuffer fetch orders overlapping triangles of one draw; the texture read is defined for one of them.
        layers = 3 if fetch else 1
        context.vertex_array(program, []).render(moderngl.TRIANGLES, 3 * layers)
        context.finish()
        results = [
            struct.unpack(f"{len(v)}f", texture.read())
            for v, texture in zip(contents, attachments)
        ]
        expected = tuple(
            below + layers * albedo * 2.0 for below, albedo in zip(*contents[:2])
        )
        assert results == [expected, *contents[1:]]
    finally:
        context.release()


@pytest.mark.parametrize(
    ("scalar", "vector", "sampler"),
    [
        ("float", "vec4", "sampler2D"),
        ("uint", "uvec4", "usampler2D"),
        ("int", "ivec4", "isampler2D"),
    ],
)
def test_a_parameter_that_is_an_attachment(tmp_path, scalar, vector, sampler):
    code = _translate(tmp_path, DIRECT.replace("TYPE", f"{scalar}4"))
    assert f"uniform {sampler} cgl_color_input_0;" in code
    assert f"CROSSGL_COLOR_OUTPUT {vector} " in code
    assert f"{vector} below = CROSSGL_COLOR_INPUT_0;" in code
    _glslang(tmp_path, code)


def test_glsl_es_requires_the_extension(tmp_path):
    code = _translate(tmp_path, SINGLE_PASS, "gles")
    assert f"\n#extension {EXTENSION} : require\n" in code
    assert "sampler2D cgl_color_input" not in code and "texelFetch" not in code
    assert "layout(location = 1) inout vec4 cgl_color_input_1;" in code


def test_attachments_with_fewer_components(tmp_path):
    code = _translate(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
struct Out { float4 color [[color(0)]]; float depth [[color(1)]]; int2 id [[color(2)]]; };
fragment Out blend(float4 color [[color(0)]], float depth [[color(1)]], int2 id [[color(2)]]) {
    Out o; o.color = color * depth; o.depth = min(depth, color.x); o.id = id.yx; return o;
}
""",
    )
    assert "#define CROSSGL_COLOR_INPUT_1 vec4(out_depth, 0, 0, 1)" in code
    assert "#define CROSSGL_COLOR_INPUT_2 ivec4(out_id, 0, 1)" in code
    assert "CROSSGL_COLOR_OUTPUT float out_depth;" in code
    _glslang(tmp_path, code)


def test_an_attachment_read_and_written_as_different_types_is_refused(tmp_path):
    source = DIRECT.replace("TYPE blend", "float2 blend").replace("TYPE", "float4")
    source = source.replace("below + below", "below.xy")
    with pytest.raises(OpenGLLoweringRefused, match="read as vec4 and written as vec2"):
        _translate(tmp_path, source)


def test_a_structure_with_other_inputs_is_refused(tmp_path):
    source = SINGLE_PASS.replace(
        "float depth [[color(3)]];",
        "float depth [[color(3)]];\n    float2 where [[point_coord]];",
    )
    with pytest.raises(ColourAttachmentInputUnsupportedError, match="nothing but"):
        _translate(tmp_path, source)


def test_programs_without_attachment_reads_do_not_change(tmp_path):
    source = SINGLE_PASS.replace(", GBuffer pixel) {", ") {\n    GBuffer pixel = {};")
    code = _translate(tmp_path, source)
    assert "CROSSGL_COLOR" not in code and EXTENSION not in code


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_the_version_stays_first_after_a_sampler_record(tmp_path, backend):
    source = (
        HEADER
        + """fragment float4 shade(Varyings in [[stage_in]], float4 below [[color(0)]],
                      depth2d<float> map [[texture(0)]]) {
    constexpr sampler s(compare_func::less, filter::linear, address::clamp_to_edge);
    return below * map.sample_compare(s, in.position.xy, 0.5);
}
"""
    )
    code = _translate(tmp_path, source, backend)
    assert "// crosstl-fixed-samplers:" in code
    assert code.index("#version") < code.index("#extension")
    if backend == "opengl":
        # glslang has no framebuffer fetch in GLSL ES either.
        _glslang(tmp_path, code)
