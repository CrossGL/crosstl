"""A Vulkan ``textureBuffer`` reads as the buffer texture that every other language spells ``samplerBuffer``."""

import pytest

import crosstl

SEPARATE = """#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer Result { float result[]; };
layout(set = 0, binding = 1) uniform textureBuffer colors;
layout(set = 0, binding = 2) uniform itextureBuffer counts;
layout(set = 0, binding = 3) uniform utextureBuffer masks;
float alpha(textureBuffer source, int index) { return texelFetch(source, index).w; }
void main() {
    int i = int(gl_GlobalInvocationID.x);
    result[0] = texelFetch(colors, i).x + float(texelFetch(counts, 2).y) + float(texelFetch(masks, 1).z);
    result[1] = alpha(colors, 3) + float(textureSize(colors));
}
"""


@pytest.mark.parametrize(
    ("target", "declarations"),
    [
        (
            "slang",
            ("Buffer<float4> colors", "Buffer<int4> counts", "Buffer<uint4> masks"),
        ),
        (
            "directx",
            ("Buffer<float4> colors", "Buffer<int4> counts", "Buffer<uint4> masks"),
        ),
        (
            "metal",
            (
                "texture_buffer<float, access::read> colors",
                "texture_buffer<int, access::read> counts",
            ),
        ),
        (
            "opengl",
            ("samplerBuffer colors", "isamplerBuffer counts", "usamplerBuffer masks"),
        ),
    ],
)
def test_texture_buffer_matches_sampler_buffer(tmp_path, target, declarations):
    separate = tmp_path / "separate.comp"
    separate.write_text(SEPARATE, encoding="utf-8")
    combined = tmp_path / "combined.comp"
    combined.write_text(
        SEPARATE.replace("textureBuffer", "samplerBuffer"), encoding="utf-8"
    )
    output = crosstl.translate(str(separate), backend=target)
    assert output == crosstl.translate(str(combined), backend=target)
    for declaration in declarations:
        assert declaration in output
