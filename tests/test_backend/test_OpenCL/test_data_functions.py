"""OpenCL C functions that rearrange, reinterpret or accumulate the lanes of vectors."""

import re

import pytest

import crosstl
from tools.coverage import validators

ACCEPTING = ["directx", "opengl", "vulkan", "slang", "cuda", "hip", "opencl", "mojo"]
VALIDATORS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
PROGRAM = """
kernel void k(global uint* o, global const uint* a, global const float* f) {
    uchar4 b = as_uchar4(a[0]);
    char4 c = as_char4(a[1]);
    ushort2 h = as_ushort2(a[2]);
    short2 g = as_short2(a[3]);
    ushort4 r = upsample(b, as_uchar4(a[1]));
    short4 t = upsample(c, b);
    o[0] = r.x + (uint)(int)t.w;
    o[1] = upsample(h.x, h.y) + as_uint(upsample(g.x, h.y));
    ulong l = upsample(a[0], a[1]);
    o[2] = (uint)(l >> 32);
    uint4 s = shuffle((uint4)(a[0], a[1], a[2], a[3]), (uint4)(3, 6, 1, 4));
    o[3] = s.x + s.w;
    float4 p = (float4)(f[0], f[1], f[2], f[3]);
    float2 w = shuffle2(p, p * 2.0f, (uint2)(5, 2));
    o[4] = as_uint(w.x + w.y);
    o[5] = dot(b, as_uchar4(a[1])) + (uint)dot(b, c) + (uint)dot(g, g);
    o[6] = dot_4x8packed_uu_uint(a[0], a[1]) + (uint)dot_4x8packed_su_int(a[0], a[1]);
    o[7] = dot_acc_sat(b, as_uchar4(a[1]), 7u) + (uint)dot_acc_sat_4x8packed_ss_int(a[0], a[1], 7);
    o[8] = vec_step(float3) * 10 + vec_step(p);
    uint2 z = as_uint2(l);
    o[9] = as_uint(c) + as_uint(h.yx) + z.x + as_uint(as_half2(a[2]));
}
"""


def crossgl(tmp_path, body, parameters="global uint* o, global const uint* a"):
    path = tmp_path / "data.cl"
    path.write_text(f"kernel void k({parameters}) {{ {body} }}", encoding="utf-8")
    return crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("target", ACCEPTING)
def test_output_compiles(tmp_path, target):
    path = tmp_path / "data.cl"
    path.write_text(PROGRAM, encoding="utf-8")
    generated = crosstl.translate(str(path), backend=target, format_output=False)
    name = VALIDATORS.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    verdict = validators.validate(name, generated, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "vector,steps",
    [("float", 1), ("int2", 2), ("float3", 4), ("uchar4", 4)],
)
def test_vec_step_counts_storage_lanes(tmp_path, vector, steps):
    assert re.search(rf"= {steps}u?;", crossgl(tmp_path, f"o[0] = vec_step({vector});"))


def test_a_shuffle_takes_only_the_low_bits_of_its_mask(tmp_path):
    code = crossgl(
        tmp_path,
        "uint4 v = (uint4)(a[0]); uint4 m = (uint4)(a[1]); o[0] = shuffle(v, m).x;",
    )
    assert "& 3u" in code


def test_a_cast_keeps_the_order_of_the_bytes(tmp_path):
    code = crossgl(tmp_path, "uchar4 b = as_uchar4(a[0]); o[0] = b.w;")
    assert "vec4<u8>(u8(x), u8(x >> 8u), u8(x >> 16u), u8(x >> 24u))" in code
