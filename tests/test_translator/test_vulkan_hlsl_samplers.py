"""Vulkan combined image samplers retain their binding and descriptor index through DXC."""

import re
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import DirectXRefusal
from tests.kernel_value_helpers import vulkan_environment
from tests.test_translator.test_device_addresses import _need

_SHADER = """#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 1) in;
layout(set = 1, binding = 5) uniform sampler2D maps[2];
layout(std430, binding = 0) buffer Result { vec4 word[]; } result;
HELPER
void main() {
    uint i = gl_GlobalInvocationID.x;
    result.word[i] = CALL;
}
"""
_HELPER = "vec4 readMap(sampler2D tex, vec2 xy) { return textureLod(tex, xy, 0.0); }"


def _source(index="i", helper=False):
    image = f"maps[{index}]" if index else "maps"
    source = _SHADER if index else _SHADER.replace("maps[2]", "maps")
    call = (
        f"readMap({image}, vec2(0.25))"
        if helper
        else f"textureLod({image}, vec2(0.25), 0.0)"
    )
    function = _HELPER if helper else ""
    if helper == "array":
        function = "vec4 readMap(sampler2D tex[2], uint k, vec2 xy) { return textureLod(tex[k], xy, 0.0); }"
        call = "readMap(maps, i, vec2(0.25))"
    return source.replace("CALL", call).replace("HELPER", function)


def _translate(tmp_path, source, target="hlsl-vulkan"):
    path = tmp_path / "sample.comp"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("extent", ["2", ""])
def test_adjacent_descriptors_keep_their_sets_and_bindings(tmp_path, extent):
    source = (
        _source("nonuniformEXT(i)")
        .replace(
            "maps[2];",
            f"maps[{extent}];\nlayout(set=1, binding=6) uniform sampler2D other;",
        )
        .replace(" = textureLod", " = textureLod(other,vec2(0.5),0.0) + textureLod")
    )
    code = _translate(tmp_path, source)
    assert f"[[vk::binding(5, 1)]] Texture2D maps[{extent}]" in code
    assert f"[[vk::binding(5, 1)]] SamplerState mapsSampler[{extent}];" in code
    assert "[[vk::binding(6, 1)]] Texture2D other " in code
    assert "[[vk::binding(6, 1)]] SamplerState otherSampler;" in code
    assert (
        "maps[NonUniformResourceIndex(i)].SampleLevel(mapsSampler[NonUniformResourceIndex(i)],"
        in code
    )
    directx = _translate(tmp_path, source, "directx")
    assert "[[vk::binding" not in directx
    assert "SamplerState mapsSampler : register(" in directx


def test_index_is_forwarded_to_an_implicit_function_sampler(tmp_path):
    code = _translate(tmp_path, _source(helper=True))
    assert "readMap(maps[i], mapsSampler[i]," in code


def test_helper_receives_the_whole_combined_descriptor_array(tmp_path):
    code = _translate(tmp_path, _source(helper="array"))
    assert "readMap(Texture2D tex[2], SamplerState texSampler[2]," in code
    assert "tex[k].SampleLevel(texSampler[k]," in code


def test_side_effecting_index_is_never_duplicated(tmp_path):
    source = _source("i++").replace("result.word[i]", "result.word[0]")
    with pytest.raises(DirectXRefusal, match="index without side effects"):
        _translate(tmp_path, source)


@pytest.mark.parametrize(
    ("index", "helper"),
    [
        ("", False),
        ("i", False),
        ("nonuniformEXT(i)", False),
        ("i", True),
        ("i", "array"),
    ],
)
def test_single_combined_binding_matches_glsl_on_vulkan(tmp_path, index, helper):
    env = _need("glslangValidator", "dxc", "spirv-val", "spirv-dis")
    hlsl = tmp_path / "sample.hlsl"
    hlsl.write_text(_translate(tmp_path, _source(index, helper)))
    count = 2 if index else 1
    words = struct.pack("<8f", 1.0, -7.0, 1.25, 3.0, 8.0, -3.0, 9.75, 21.0)
    (tmp_path / "pixels").write_bytes(words[: 16 * count])
    manifest = tmp_path / "images"
    # Set 1 binding 5. One combined sampler binding with count RGBA32F 2D images.
    manifest.write_text(f"1 5 1 {count} 109 1 1 1 1 1 1 1 1 0 pixels\n")
    guard = b"\x11" * 16
    for entry, args, source in (
        (
            "main",
            ["glslangValidator", "-V", "--target-env", "vulkan1.2", "-o"],
            tmp_path / "sample.comp",
        ),
        (
            "CSMain",
            [
                "dxc",
                "-spirv",
                "-fspv-target-env=vulkan1.2",
                "-T",
                "cs_6_6",
                "-E",
                "CSMain",
                "-WX",
                "-Fo",
            ],
            hlsl,
        ),
    ):
        binary = tmp_path / f"{entry}.spv"
        subprocess.run([*args, binary, source], check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.2", binary], check=True)
        assembly = subprocess.check_output(["spirv-dis", binary], text=True)
        if entry == "CSMain":
            for name in ("maps", "mapsSampler"):
                assert re.search(rf"OpDecorate %{name} Binding 5\b", assembly)
                assert re.search(rf"OpDecorate %{name} DescriptorSet 1\b", assembly)
        result = tmp_path / f"{entry}.out"
        result.write_bytes(guard * (count + 1))
        run = subprocess.run(
            [
                env["CROSSTL_CONFORMANCE_VKRUN"],
                binary,
                entry,
                str(count),
                "1",
                "1",
                f"0:inout:{result}",
                f"res:{manifest}",
            ],
            env=vulkan_environment(env),
            capture_output=True,
            text=True,
        )
        if run.returncode == 3:
            pytest.skip(run.stdout or run.stderr)
        assert run.returncode == 0, run.stdout + run.stderr
        assert result.read_bytes() == words[: 16 * count] + guard
