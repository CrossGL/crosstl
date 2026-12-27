"""Reads and writes of a chosen mipmap level of Metal textures with an access qualifier."""

import pytest

import crosstl
from crosstl.backend.import_refusals import MetalImportRefused

SOURCE = """
#include <metal_stdlib>
using namespace metal;
static half4 fetch(texture2d<half, access::read> t, uint2 p, uint level) {
    return t.read(p, level) + half4(t.get_width(level));
}
kernel void k(texture2d<half, access::read> a [[texture(0)]], texture2d_array<uint, access::read> z [[texture(1)]],
              texture2d<half, access::write> o [[texture(2)]], constant uint& level [[buffer(0)]],
              uint2 p [[thread_position_in_grid]]) {
    o.write(fetch(a, p, level) + half4(z.read(p, 2, 1)), p, 0);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    ("target", "reads"),
    [
        ("cgl", ("texelFetch(t, p, level)", "textureSize(t, level).x")),
        ("wgsl", ("textureLoad(t, p, level)", "textureLoad(z, ")),
        ("directx", ("t.Load(int3(p, level))",)),
        ("opengl", ("texelFetch(t, ivec2(p), int(level))",)),
        ("metal", ("t.read(uint2(p), uint(level))",)),
        ("vulkan", ("OpImageFetch", " Lod ")),
    ],
)
def test_a_read_keeps_its_level(tmp_path, target, reads):
    code = _translate(tmp_path, SOURCE, target)
    for read in reads:
        assert read in code, code


def test_layers_and_level_zero_need_no_sampled_texture(tmp_path):
    source = (
        SOURCE.replace("read(p, level)", "read(p, 0)")
        .replace("width(level)", "width(0)")
        .replace("p, 2, 1", "p, 2")
    )
    code = _translate(tmp_path, source, "cgl")
    assert "imageLoad(t, p)" in code
    assert "imageLoad(z, uvec3(p, 2))" in code


def test_a_write_to_another_level_is_refused(tmp_path):
    with pytest.raises(MetalImportRefused, match="write of a level"):
        _translate(tmp_path, SOURCE.replace("p, 0);", "p, 1);"), "cgl")
