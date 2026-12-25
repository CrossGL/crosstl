"""Dual-source blending outputs and explicit locations, in and out of Slang and WGSL."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused

SOURCES = {
    "frag": (
        """#version 460
layout(location = 0, index = 0) out vec4 a;
layout(location = 0, index = 1) out vec4 b;
void main() { a = vec4(1.0); b = vec4(0.5); }
"""
    ),
    "slang": (
        """struct O {
    [[vk::location(0)]] [[vk::index(0)]] float4 a : SV_Target0;
    [[vk::location(0)]] [[vk::index(1)]] float4 b : SV_Target1;
};
[shader("fragment")] O main() { O o; o.a = float4(1.0); o.b = float4(0.5); return o; }
"""
    ),
    "wgsl": (
        """enable dual_source_blending;
struct O { @location(0) @blend_src(0) a: vec4f, @location(0) @blend_src(1) b: vec4f };
@fragment fn main() -> O { var o: O; o.a = vec4f(1.0); o.b = vec4f(0.5); return o; }
"""
    ),
}
COMPILERS = {
    "slang": ["slangc", "-target", "spirv", "-o", "out.spv"],
    "wgsl": ["naga"],
}
VARYINGS = """struct V {
    [[vk::location(3)]] float2 uv : TEXCOORD0;
    [[vk::location(1)]] float4 c : COLOR;
    float4 p : SV_Position;
};
[shader("vertex")] V vmain([[vk::location(5)]] float2 a : A) {
    V v; v.uv = a; v.c = a.xyxy; v.p = float4(1.0); return v;
}
[shader("fragment")] float4 fmain(V v) : SV_Target { return v.c + v.uv.x; }
"""


def _translate(tmp_path, source, extension, target):
    path = tmp_path / f"shader.{extension}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target in COMPILERS and shutil.which(COMPILERS[target][0]):
        output = tmp_path / f"out.{target}"
        output.write_text(code)
        ran = subprocess.run(
            [*COMPILERS[target], str(output)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr + code
    return code


@pytest.mark.parametrize("extension", SOURCES)
def test_the_second_source_keeps_its_index(tmp_path, extension):
    source = SOURCES[extension]
    code = _translate(tmp_path, source, extension, "slang")
    assert re.search(r"\[\[vk::location\(0\)\]\] float4 a : SV_Target0?;", code), code
    assert "[[vk::location(0)]] [[vk::index(1)]] float4 b : SV_Target1;" in code
    code = _translate(tmp_path, source, extension, "wgsl")
    assert code.count("enable dual_source_blending;") == 1
    assert "@location(0) @blend_src(0) a: vec4<f32>," in code
    assert "@location(0) @blend_src(1) b: vec4<f32>," in code
    code = _translate(tmp_path, source, extension, "vulkan")
    assert len(re.findall(r"OpDecorate %\S+ Index 1", code)) == 1


def test_an_index_of_zero_alone_enables_nothing(tmp_path):
    source = SOURCES["frag"].replace("location = 0, index = 1", "location = 1")
    code = _translate(tmp_path, source, "frag", "wgsl")
    assert "blend_src" not in code and "dual_source" not in code


@pytest.mark.parametrize("target", ["slang", "wgsl", "vulkan", "opengl"])
def test_slang_locations_place_varyings(tmp_path, target):
    code = _translate(tmp_path, VARYINGS, "slang", target)
    patterns = {
        "slang": [
            r"\[\[vk::location\(3\)\]\] float2 uv",
            r"\[\[vk::location\(1\)\]\] float4 c",
            r"\[\[vk::location\(5\)\]\] float2 a",
        ],
        "wgsl": [
            r"\n    @location\(3\) uv:",
            r"\n    @location\(1\) c:",
            r"@location\(5\) a:",
        ],
        "vulkan": [rf"OpDecorate %\S+ Location {n}\n" for n in (1, 3, 5)],
        "opengl": [
            r"location = 3\) out vec2",
            r"location = 1\) in vec4",
            r"location = 5\) in vec2",
        ],
    }[target]
    for pattern in patterns:
        assert re.search(pattern, code), code


def test_a_target_at_another_location_is_refused(tmp_path):
    source = (
        '[shader("fragment")] void main([[vk::location(2)]] out float4 c : SV_Target0)'
        " { c = float4(1.0); }"
    )
    with pytest.raises(SlangImportRefused, match="names another attachment"):
        _translate(tmp_path, source, "slang", "vulkan")


def test_a_matrix_multiplies_a_swizzle_in_spirv(tmp_path):
    source = (
        "#version 460\nlayout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer F { vec4 f; };\n"
        "void main() { vec4 c = f; c.xz *= mat2(1.0, 2.0, 3.0, 4.0); f = c; }\n"
    )
    code = _translate(tmp_path, source, "comp", "vulkan")
    assert "OpVectorTimesMatrix" in code
