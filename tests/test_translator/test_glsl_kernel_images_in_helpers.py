"""Helpers that read an image which a kernel passes them.

A GLSL parameter can't name the format of its image (GLSL 4.60 section 4.10), and glslang refuses an image with a format
for a parameter that is read. Each helper is written for the images it is called with.
"""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Tile { texture2d<uint, access::read> image; uint2 offset; };
static uint pick(texture2d<uint, access::read> a, texture2d<uint, access::read> b, uint2 at) {
    return a.read(at).x * 10 + b.read(at).x;
}
static void put(texture2d<uint, access::write> t, uint2 at, uint v) { t.write(uint4(v), at); }
static void bump(texture2d<uint, access::read_write> t, uint2 at) { t.write(t.read(at) + 1, at); }
static uint load(Tile t, uint2 at) { return t.image.read(at + t.offset).x; }
static uint twice(Tile t, uint2 at) { return load(t, at) * 2; }
kernel void run(
    uint2 id [[thread_position_in_grid]],
    texture2d<uint, access::read> input [[texture(0)]],
    texture2d<uint, access::read> buffer [[texture(1)]],
    texture2d<uint, access::write> output [[texture(2)]],
    texture2d<uint, access::read_write> both [[texture(3)]])
{
    const Tile tile{input, uint2(1, 2)};
    put(output, id, pick(input, buffer, id) + pick(buffer, input, id) + twice(tile, id));
    bump(both, id);
}
"""


@pytest.mark.parametrize("target", ["opengl", "gles"])
def test_helpers_read_the_images_of_the_kernel(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    # ``input`` and ``buffer`` are words of GLSL, so the images have other names.
    assert "imageLoad(input_, " in code and "imageLoad(buffer_, " in code
    compiler = shutil.which("glslangValidator")
    if compiler is None:
        pytest.skip("glslangValidator is not on PATH")
    shader = tmp_path / "kernel.comp"
    shader.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [compiler, str(shader)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + code
