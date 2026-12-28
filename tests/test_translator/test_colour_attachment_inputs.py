"""Fragment inputs that read colour attachments (MSL programmable blending).

HLSL emitted them as ``SV_Target`` inputs, which DXC rejects, and GLSL and SPIR-V as interpolated inputs, which read a
varying instead of the attachment. See :mod:`crosstl.translator.semantics.colour_attachment_inputs`, and
``test_glsl_framebuffer_fetch.py`` for OpenGL output.
"""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.colour_attachment_inputs import (
    ColourAttachmentInputUnsupportedError,
)

SINGLE_PASS = """
#include <metal_stdlib>
using namespace metal;

struct Varyings {
    float4 position [[position]];
};

struct GBufferData {
    half4 albedo [[color(1)]];
    half4 normal [[color(2)]];
};

struct Lighting {
    half4 lighting [[color(0)]];
};

fragment Lighting light(Varyings in [[stage_in]], GBufferData gbuffer) {
    Lighting out;
    out.lighting = gbuffer.albedo * gbuffer.normal.w;
    return out;
}
"""

DIRECT_INPUT = """
#include <metal_stdlib>
using namespace metal;

struct Varyings {
    float4 position [[position]];
};

fragment half4 blend(Varyings in [[stage_in]], half4 destination [[color(0)]]) {
    return destination * 0.5h;
}
"""


HEADER = """#include <metal_stdlib>
using namespace metal;
struct Varyings { float4 position [[position]]; };
"""
# Attachments 0 and 2 are read and written, 1 and 3 are read only, 4 is written only.
MIXED = HEADER + """struct GBuffer {
    float4 lighting [[color(0)]];
    half4 albedo [[color(1)]];
    uint2 id [[color(2)]];
    float depth [[color(3)]];
};
struct Outputs {
    float4 lighting [[color(0)]];
    uint2 id [[color(2)]];
    float4 copy [[color(4)]];
};
fragment Outputs light(Varyings in [[stage_in]], GBuffer pixel) {
    Outputs out;
    out.lighting = pixel.lighting + float4(pixel.albedo) * pixel.depth;
    out.id = pixel.id + 1;
    out.copy = pixel.lighting;
    if (pixel.depth > 5) {
        out.lighting = float4(7);
        return out;
    }
    return out;
}
"""
VERTEX = """#version 450
void main() {
    int corner = gl_VertexID % 3;
    gl_Position = vec4(corner == 1 ? 3 : -1, corner == 2 ? 3 : -1, 0, 1);
}
"""


def _translate(tmp_path, source, backend, name="light.metal"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    ("source", "name"), [(SINGLE_PASS, "gbuffer.albedo"), (DIRECT_INPUT, "destination")]
)
def test_webgl_refuses_colour_attachment_inputs(tmp_path, source, name):
    with pytest.raises(ColourAttachmentInputUnsupportedError) as raised:
        _translate(tmp_path, source, "webgl")
    assert (
        raised.value.project_diagnostic_code
        == "project.translate.webgl-colour-attachment-input-unsupported"
    )
    assert f"through input '{name}'" in str(raised.value)
    assert "no framebuffer fetch" in str(raised.value)


def test_direct3d_reads_textures_and_rasterizer_ordered_views(tmp_path):
    code = _translate(tmp_path, MIXED, "directx")
    assert "Texture2D cgl_color_input_1 :" in code
    assert "Texture2D cgl_color_input_3 :" in code
    assert "RasterizerOrderedTexture2D<float4> cgl_color_attachment_0 :" in code
    assert "RasterizerOrderedTexture2D<uint4> cgl_color_attachment_2 :" in code
    # What the entry point still returns are the colours of the attachments that it does not read.
    kept = code.split("struct Outputs_kept {")[1].split("}")[0]
    assert kept.split() == ["float4", "copy:", "SV_TARGET4;"]
    assert "[earlydepthstencil]\nOutputs_kept PSMain(" in code
    # Each return stores the colours first.
    assert code.count("return cgl_kept") == 2
    assert len(re.findall(r"cgl_color_attachment_0\[[^;]*\] = ", code)) == 2
    if shutil.which("dxc"):
        path = tmp_path / "light.hlsl"
        path.write_text(code, encoding="utf-8")
        command = ["dxc", "-T", "ps_6_2", "-E", "PSMain", "-enable-16bit-types"]
        result = subprocess.run([*command, str(path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("backend", ["vulkan", "slang"])
def test_vulkan_reads_input_attachments(tmp_path, backend):
    code = _translate(tmp_path, MIXED, backend)
    for index in range(4):
        assert (
            f"InputAttachmentIndex {index}\n" in code
            or f"[[vk::input_attachment_index({index})]]" in code
        )
    if backend == "vulkan" and shutil.which("spirv-as") and shutil.which("spirv-val"):
        assembly, module = tmp_path / "light.spvasm", tmp_path / "light.spv"
        assembly.write_text(code, encoding="utf-8")
        target = ["--target-env", "vulkan1.1"]
        for command in (
            ["spirv-as", *target, str(assembly), "-o", str(module)],
            ["spirv-val", *target, str(module)],
        ):
            result = subprocess.run(command, capture_output=True, text=True)
            assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["directx", "vulkan", "slang"])
@pytest.mark.parametrize("depth", [2.0, 6.0])
def test_a_draw_reads_and_writes_the_attachments(tmp_path, backend, depth):
    """Draws a triangle with the output, read back and written as OpenGL's textures and images."""
    moderngl = pytest.importorskip("moderngl")
    # GLSL ends the interlock in one place, before the only return.
    source = MIXED.replace("float4(7);\n        return out;", "float4(7);")
    assert source != MIXED
    suffix = {"directx": "hlsl", "vulkan": "spvasm", "slang": "slang"}[backend]
    code = _translate(tmp_path, source, backend)
    code = _translate(tmp_path, code, "opengl", f"light.{suffix}")
    # One triangle covers the pixel, so nothing has to be ordered.
    for line in (
        "#extension GL_ARB_fragment_shader_interlock : require",
        "layout(pixel_interlock_ordered) in;",
        "beginInvocationInterlockARB();",
        "endInvocationInterlockARB();",
    ):
        assert (line in code) == (backend == "directx")
        code = code.replace(line, "")
    contents = {
        0: ("f4", (1.0, 2.0, 3.0, 4.0)),
        1: ("f4", (0.5, 0.25, 2.0, 1.0)),
        2: ("u4", (5, 6, 0, 0)),
        3: ("f4", (depth, 0.0, 0.0, 0.0)),
        4: ("f4", (9.0,) * 4),
    }
    try:
        context = moderngl.create_standalone_context(backend="egl")
    except Exception as error:
        pytest.skip(f"no OpenGL context: {error}")
    try:
        if context.version_code < 450:
            pytest.skip("the driver's OpenGL is older than 4.5")
        if "GL_EXT_shader_image_load_formatted" not in context.extensions:
            pytest.skip("the driver loads no image without a format")
        textures = {
            index: context.texture(
                (1, 1),
                4,
                struct.pack("4I" if kind == "u4" else "4f", *texel),
                dtype=kind,
            )
            for index, (kind, texel) in contents.items()
        }
        for texture in textures.values():
            texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        program = context.program(vertex_shader=VERTEX, fragment_shader=code)
        for unit, kind, index in re.findall(
            r"layout\(binding = (\d+)\) uniform \w+ cgl_color_(input|attachment)_(\d);",
            code,
        ):
            if kind == "input":
                textures[int(index)].use(int(unit))
            else:
                textures[int(index)].bind_to_image(int(unit), read=True, write=True)
        # The colours that the shader returns go to textures of their own, at their attachment's number.
        targets = {
            index: context.texture((1, 1), 4, bytes(16), dtype=contents[index][0])
            for index in range(5)
        }
        context.framebuffer(list(targets.values())).use()
        context.vertex_array(program, []).render(moderngl.TRIANGLES, 3)
        context.memory_barrier()
        context.finish()
        written = textures if backend == "directx" else targets
        lighting = struct.unpack("4f", written[0].read())
        identifier = struct.unpack("4I", written[2].read())[:2]
        copied = struct.unpack("4f", targets[4].read())
    finally:
        context.release()
    below, albedo = contents[0][1], contents[1][1]
    expected = [b + a * depth for b, a in zip(below, albedo)]
    assert lighting == ((7.0,) * 4 if depth > 5 else tuple(expected))
    assert identifier == (6, 7)
    assert copied == below


KEPT = HEADER + """struct Outputs { half4 colour [[color(0)]]; MEMBER };
fragment Outputs light(Varyings in [[stage_in]], half4 below [[color(0)]]) {
    Outputs out;
    out.colour = below;
    STATEMENT
    return out;
}
"""


@pytest.mark.parametrize(
    ("member", "statement", "reason"),
    [
        ("", "if (below.x > 1) discard_fragment();", "discards fragments"),
        ("float d [[depth(any)]];", "out.d = 1;", "writes the depth"),
        ("uint m [[sample_mask]];", "out.m = 1;", "writes the depth"),
        (
            "half4 second [[color(0), index(1)]];",
            "out.second = below;",
            "gives blending a second colour",
        ),
    ],
)
def test_direct3d_refuses_stores_that_a_later_stage_would_undo(
    tmp_path, member, statement, reason
):
    source = KEPT.replace("MEMBER", member).replace("STATEMENT", statement)
    with pytest.raises(ColourAttachmentInputUnsupportedError, match=reason):
        _translate(tmp_path, source, "directx")
    # Vulkan writes the attachment as it would without the input, after the tests.
    assert "SubpassData" in _translate(tmp_path, source, "vulkan")


@pytest.mark.parametrize(
    "output",
    [
        "void main(vec4 below @gl_FragColor0, out vec4 colour @gl_FragColor0)",
        "void main(vec4 below @gl_FragColor0, out Result colour)",
    ],
)
def test_direct3d_refuses_a_read_attachment_that_a_parameter_writes(tmp_path, output):
    member = ".colour" if "Result" in output else ""
    source = f"""shader Blend {{
        struct Result {{ vec4 colour @location(0); }}
        fragment {{ {output} {{ colour{member} = below * 2.0; }} }}
    }}"""
    with pytest.raises(ColourAttachmentInputUnsupportedError, match="not return"):
        _translate(tmp_path, source, "directx", "blend.cgl")


def test_colour_outputs_alone_still_translate(tmp_path):
    source = SINGLE_PASS.replace(", GBufferData gbuffer", "").replace(
        "gbuffer.albedo * gbuffer.normal.w", "half4(1.0h)"
    )
    path = tmp_path / "light.metal"
    path.write_text(source, encoding="utf-8")
    for backend in ("directx", "vulkan", "opengl"):
        assert crosstl.translate(str(path), backend=backend).strip()


def test_metal_keeps_programmable_blending(tmp_path):
    path = tmp_path / "light.metal"
    path.write_text(SINGLE_PASS, encoding="utf-8")
    metal = crosstl.translate(str(path), backend="metal")
    assert "[[color(1)]]" in metal


def test_slang_takes_halves_and_integers_for_the_first_render_target(tmp_path):
    source = HEADER + """struct Outputs { TYPE4 colour [[color(0)]]; };
fragment Outputs light(Varyings in [[stage_in]], texture2d<TYPE> image [[texture(0)]]) {
    Outputs out;
    TYPE4 texel = image.read(uint2(in.position.xy));
    out.colour = texel;
    return out;
}
"""
    for scalar in ("half", "uint", "int"):
        code = _translate(tmp_path, source.replace("TYPE", scalar), "slang")
        assert f"{scalar}4 colour : SV_Target;" in code
        assert f"{scalar}4 texel = image.Load(" in code
