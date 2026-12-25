"""Helper functions with storage image parameters in WGSL output."""

import pytest

import crosstl
from tools.coverage import validators

GLSL = """#version 450
layout(local_size_x = 1) in;
layout(binding = 0, rgba8) uniform image2D a;
layout(binding = 1, r32f) uniform image2D b;
layout(binding = 2, rgba16f) writeonly uniform image2D c;
void put(writeonly image2D im, ivec2 p, vec4 v) { imageStore(im, p, v); }
vec4 get(image2D a, ivec2 p) { return imageLoad(a, p) + vec4(imageSize(a), 0, 0); }
void both(image2D im, ivec2 p) { put(im, p, get(im, p) * 2.0); }
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    put(a, p, get(b, p));
    put(c, p, vec4(1));
    both(b, p);
}
"""

METAL = """
#include <metal_stdlib>
using namespace metal;
static void put(texture2d<float, access::write> t, uint2 o, float4 v) { t.write(saturate(v) * o.x, o); }
fragment float4 first(float4 p [[position]], texture2d<float, access::write> o [[texture(1)]],
                      texture2d<float, access::write> q [[texture(2)]]) {
    put(o, uint2(p.xy), p);
    put(q, uint2(p.xy), 2 * p);
    return p;
}
fragment float4 second(float4 p [[position]], texture2d<float, access::write> o [[texture(3)]]) {
    put(o, uint2(p.xy), p);
    return p;
}
"""


def _wgsl(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="wgsl", format_output=False)


@pytest.mark.parametrize(
    ("source", "suffix", "stage", "names"),
    [
        (GLSL, ".comp", "compute", ("put_a", "put_b", "put_c", "get_b", "both_b")),
        (METAL, ".metal", "fragment", ("put_o", "put_q", "put_second_o")),
    ],
)
def test_a_helper_is_written_for_each_image(tmp_path, source, suffix, stage, names):
    code = _wgsl(tmp_path, source, suffix)
    for name in names:
        assert code.count(f"fn {name}(") == 1
    if stage == "compute":
        assert "texture_storage_2d<rgba8unorm, write>" in code
        assert "texture_storage_2d<r32float, read_write>" in code
    if validators.available("wgsl"):
        result = validators.validate("wgsl", code, stage)
        assert result.accepted, result.log
