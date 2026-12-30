"""The descriptor selected non-uniformly determines the SPIR-V capability."""

import re
import shutil
import subprocess

import pytest

import crosstl

from .test_non_uniform_indices import GLSL_TEXTURES, HLSL_TEXTURES

BUFFER = """#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 1) in;
layout(set=0, binding=0, std430) readonly buffer A { uint word; } a[2];
layout(set=0, binding=1, std430) buffer Out { uint x[]; } o;
void main() {
    uint i = gl_GlobalInvocationID.x;
    o.x[i] = a[nonuniformEXT(i)].word;
}
"""

IMAGE = """#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 1) in;
layout(binding=0, r32ui) readonly uniform uimage2D a[2];
layout(binding=1, std430) buffer Out { uint x[]; } o;
void main() {
    uint i = gl_GlobalInvocationID.x;
    o.x[i] = imageLoad(a[nonuniformEXT(i)], ivec2(0)).x;
}
"""

ATTACHMENT = """#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(location=0) flat in uint i;
layout(input_attachment_index=0, binding=0) uniform subpassInput a[2];
layout(location=0) out vec4 color;
void main() { color = subpassLoad(a[nonuniformEXT(i)]); }
"""

SAMPLER = """#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(location = 0) flat in uint idx;
layout(location = 1) in vec2 uv;
layout(binding = 0) uniform sampler samplers[4];
layout(binding=1) uniform texture2D tx;
layout(location = 0) out vec4 o_color;
void main() { o_color = texture(sampler2D(tx,samplers[nonuniformEXT(idx)]), uv); }
"""

STORAGE = """shader Read {
    StructuredBuffer<uint> tables[];
    RWStructuredBuffer<uint> result;
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint k = result[0];
            result[0] = tables[NonUniformResourceIndex(k)][0];
        }
    }
}
"""


def _translate(tmp_path, name, shader, kind):
    path = tmp_path / name
    path.write_text(shader)
    asm = crosstl.translate(str(path), backend="vulkan", format_output=False)
    capabilities = re.findall(r"^OpCapability (\w+ArrayNonUniformIndexing)$", asm, re.M)
    assert capabilities == ([kind + "ArrayNonUniformIndexing"] if kind else [])
    assert "OpCapability ShaderNonUniform" in asm
    assert re.search(r"OpDecorate %\w+ NonUniform$", asm, re.M)
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        src, out = tmp_path / "out.spvasm", tmp_path / "out.spv"
        src.write_text(asm)
        subprocess.run(
            ["spirv-as", "--target-env", "vulkan1.1", src, "-o", out], check=True
        )
        subprocess.run(["spirv-val", "--target-env", "vulkan1.1", out], check=True)


@pytest.mark.parametrize(
    "name, shader, kind",
    [
        ("sampler.frag", SAMPLER, None),
        ("kernel.cgl", STORAGE, "StorageBuffer"),
        ("block.comp", BUFFER, "StorageBuffer"),
        (
            "uniform.comp",
            BUFFER.replace("std430) readonly buffer A", "std140) uniform A"),
            "UniformBuffer",
        ),
        ("texture.frag", GLSL_TEXTURES, "SampledImage"),
        ("texture.frag.hlsl", HLSL_TEXTURES, "SampledImage"),
        ("image.comp", IMAGE, "StorageImage"),
        ("input.frag", ATTACHMENT, "InputAttachment"),
        (
            "read.comp",
            IMAGE.replace("uimage2D", "uimageBuffer").replace("ivec2(0)", "0"),
            "StorageTexelBuffer",
        ),
        (
            "sample.comp",
            IMAGE.replace(", r32ui", "")
            .replace("readonly uniform uimage2D", "uniform usamplerBuffer")
            .replace("imageLoad", "texelFetch")
            .replace("ivec2(0)", "0"),
            "UniformTexelBuffer",
        ),
    ],
)
def test_nonuniform_descriptor_capability(tmp_path, name, shader, kind):
    _translate(tmp_path, name, shader, kind)


@pytest.mark.parametrize("array", [True, False])
def test_nonuniform_element_inside_one_buffer_needs_no_descriptor_capability(
    tmp_path, array
):
    source = STORAGE.replace(
        "tables[NonUniformResourceIndex(k)][0]", "tables[0][NonUniformResourceIndex(k)]"
    )
    if not array:
        source = source.replace("tables[]", "tables").replace("tables[0]", "tables")
    _translate(tmp_path, "element.cgl", source, None)


@pytest.mark.parametrize("index", ["0", "i"])
def test_unmarked_descriptor_access_adds_no_nonuniform_capabilities(tmp_path, index):
    path = tmp_path / "regular.comp"
    path.write_text(IMAGE.replace("nonuniformEXT(i)", index))
    asm = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert "OpImageRead" in asm
    assert not re.search(r"^OpCapability .*NonUniform", asm, re.M)
