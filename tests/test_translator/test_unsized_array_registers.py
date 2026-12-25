"""An unsized array of textures that has one Vulkan binding next to other textures."""

import shutil
import subprocess

import pytest

from crosstl import translate

SOURCE = """#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x=8) in;
layout(set=0, binding=0) uniform sampler2D tex[];
layout(set=0, binding=1) uniform sampler smp;
layout(set=0, binding=2) uniform texture2D t2;
layout(set=0, binding=3) buffer S { vec4 o[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    o[i] = textureLod(tex[nonuniformEXT(i)], vec2(0), 0.0)
         + textureLod(sampler2D(t2, smp), vec2(0), 0.0);
}
"""


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.comp"
    path.write_text(SOURCE)
    return path


def test_slang_gives_the_array_no_register(source, tmp_path):
    text = translate(str(source), backend="slang", format_output=False)

    assert "[[vk::binding(0, 0)]] Sampler2D<float4> tex[];" in text
    assert "t2 : register(t2, space0);" in text
    if shutil.which("slangc"):
        path = tmp_path / "out.slang"
        path.write_text(text)
        for target, output in (("spirv", "out.spv"), ("hlsl", "out.hlsl")):
            command = ["slangc", str(path), "-target", target, "-entry", "main"]
            command += ["-stage", "compute", "-o", str(tmp_path / output)]
            done = subprocess.run(command, capture_output=True, text=True)
            assert done.returncode == 0, done.stderr


def test_hlsl_gives_the_array_a_space_of_its_own(source, tmp_path):
    text = translate(str(source), backend="directx", format_output=False)

    assert "Texture2D tex[] : register(t0, space1);" in text
    assert "SamplerState texSampler : register(s0, space1);" in text
    assert "Texture2D t2 : register(t2);" in text
    if shutil.which("dxc"):
        path = tmp_path / "out.hlsl"
        path.write_text(text)
        command = ["dxc", "-T", "cs_6_6", "-E", "CSMain", str(path)]
        done = subprocess.run(command, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


def test_an_array_that_nothing_follows_keeps_its_register(tmp_path):
    path = tmp_path / "source.comp"
    path.write_text(
        SOURCE.replace("binding=2", "binding=4").replace("binding=0", "binding=5")
    )

    assert "tex[] : register(t5)" in translate(
        str(path), backend="directx", format_output=False
    )
    assert "tex[] : register(t5, space0)" in translate(
        str(path), backend="slang", format_output=False
    )
