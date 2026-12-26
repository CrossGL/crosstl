"""Entry points of a Metal file whose resources have one name and different types, in one HLSL file."""

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
constexpr sampler linear(filter::linear, address::clamp_to_edge);
static float4 height_at(texture2d<float> image, float2 uv) { return image.sample(linear, uv, level(0)); }
kernel void smooth(texture2d<float> height [[texture(0)]], device float* values [[buffer(0)]],
                   uint i [[thread_position_in_grid]]) {
    values[i] += height_at(height, float2(i) * 0.25).x;
}
kernel void raise(texture2d<float, access::read_write> height [[texture(0)]], device int* values [[buffer(0)]],
                  uint2 position [[thread_position_in_grid]]) {
    height.write(height.read(position) + 1.0, position);
    values[position.x] += 2;
}
fragment float4 show(float4 position [[position]], texture2d<float> height [[texture(0)]]) {
    return height_at(height, position.xy);
}
"""


def test_each_entry_point_uses_the_resource_that_it_declares(tmp_path):
    path = tmp_path / "terrain.metal"
    path.write_text(SOURCE)
    hlsl = crosstl.translate(str(path), backend="directx", format_output=False)
    images = dict(re.findall(r"(?m)^((?:RW)?Texture2D(?:<\w+>)?) (\w+)", hlsl))
    assert set(images) == {"Texture2D", "RWTexture2D<float4>"}
    written = images["RWTexture2D<float4>"]
    assert images["Texture2D"] != written
    assert re.search(rf"\b{written}\[\w+\] = ", hlsl)
    buffers = dict(re.findall(r"(?m)^RWStructuredBuffer<(\w+)> (\w+)", hlsl))
    assert set(buffers) == {"float", "int"} and len(set(buffers.values())) == 2


@pytest.mark.skipif(not shutil.which("dxc"), reason="needs DXC")
def test_direct3d_accepts_every_entry_point(tmp_path):
    path = tmp_path / "terrain.metal"
    path.write_text(SOURCE)
    hlsl = crosstl.translate(str(path), backend="directx", format_output=False)
    (tmp_path / "out.hlsl").write_text(hlsl)
    for entry, profile in (
        ("CSMain", "cs_6_2"),
        ("CSMain_2", "cs_6_2"),
        ("PSMain", "ps_6_2"),
    ):
        command = ["dxc", "-T", profile, "-E", entry, "out.hlsl"]
        ran = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr
