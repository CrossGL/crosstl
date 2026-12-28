"""Metal's ``is_null_texture``: a register with nothing bound to it reports a size of 0 in HLSL, elsewhere the host tells."""

import re
import shutil
import subprocess

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """
#include <metal_stdlib>
using namespace metal;
float4 pick(texture2d<float> t, uint2 i) { return is_null_texture(t) ? float4(1) : t.read(i); }
kernel void k(texture2d<float> plain [[texture(0)]],
              texture2d_ms<float> samples [[texture(1)]],
              texture2d<float, access::write> written [[texture(2)]],
              texture1d<float> line [[texture(3)]],
              depth2d_array<float> layers [[texture(4)]],
              array<texture2d<float>, 3> many [[texture(5)]],
              texture_buffer<float> texels [[texture(9)]],
              uint2 i [[thread_position_in_grid]]) {
    float4 v = pick(plain, i) + pick(many[1], i);
    if (!is_null_texture(samples)) v += samples.read(i, 0);
    if (!is_null_texture(line)) v += line.read(i.x);
    if (!is_null_texture(layers)) v += layers.read(i, 0);
    if (!is_null_texture(texels)) v += texels.read(i.x);
    if (!is_null_texture(written)) written.write(v, i);
}
"""

OWN_FUNCTION = """
#include <metal_stdlib>
using namespace metal;
bool is_null_texture(uint x) { return x == 3; }
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[i] = is_null_texture(i) ? 1 : 2;
}
"""


def _hlsl(tmp_path, source):
    path = tmp_path / "k.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend="directx")


def test_a_texture_is_null_when_its_size_is_zero(tmp_path):
    code = _hlsl(tmp_path, SOURCE)
    assert "is_null_texture" not in code
    assert re.search(r"all\(textureSize\(t, 0\) == 0\) \?", code)
    for name in ("samples", "line", "layers", "texels", "written"):
        assert re.search(rf"!all\(\w+\({name}\w*(, 0)?\) == 0\)", code), name


def test_dxc_accepts_the_size_checks(tmp_path):
    dxc = shutil.which("dxc")
    if not dxc:
        pytest.skip("dxc is not installed")
    path = tmp_path / "k.hlsl"
    path.write_text(_hlsl(tmp_path, SOURCE))
    command = [
        dxc,
        "-T",
        "cs_6_0",
        "-E",
        "CSMain",
        str(path),
        "-Fo",
        str(tmp_path / "k.dxil"),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_a_function_of_the_program_keeps_that_name(tmp_path):
    code = _hlsl(tmp_path, OWN_FUNCTION)
    assert "bool is_null_texture(uint x)" in code
    assert "textureSize" not in code


# Apple's volumetric lighting reads the volume of the previous frame when there is one.
PREVIOUS = """
#include <metal_stdlib>
using namespace metal;
float blend(texture3d<float> prev, uint3 i) {
    return is_null_texture(prev) ? 0.0 : prev.read(i).x;
}
float outer(texture3d<float> volume, uint3 i) { return blend(volume, i); }
kernel void scatter(texture3d<float> prev [[texture(0)]], texture3d<float, access::write> next [[texture(1)]],
                    uint3 i [[thread_position_in_grid]]) {
    float value = outer(prev, i);
    if (!is_null_texture(prev)) value += 1.0;
    next.write(float4(value), i);
}
"""


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl", "slang"])
def test_the_host_tells_other_targets_whether_a_texture_is_null(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(PREVIOUS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "is_null_texture" not in code
    assert "scatter_prev_is_null" in code
    if target != "vulkan":
        # Both functions take the answer from their caller.
        assert re.search(r"outer\w*\(prev, \w+, scatter_prev_is_null\)", code), code
        assert re.search(r"blend\w*\(volume, i, volume_is_null\)", code), code
    language = {"opengl": "glsl", "vulkan": "spirv"}.get(target, target)
    if target == "opengl":
        version, rest = code.split("\n", 1)
        macro = "#define CROSSGL_SPECIALIZE_scatter_prev_is_null true"
        code = "\n".join((version, macro, rest))
    if not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    verdict = validators.validate(language, code)
    assert verdict.accepted, verdict.log


def test_other_targets_keep_a_function_of_the_program(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(OWN_FUNCTION)
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "bool is_null_texture(uint x)" in code
    assert "is_null;" not in code
