"""OpenCL C vectors of 8 and 16 components, which CrossGL holds as structures of two halves."""

import math

import pytest

import crosstl
from crosstl.backend.OpenCL.vector_components import (
    OpenCLVectorComponentUnsupportedError,
)
from tests.kernel_value_helpers import kernel_values

VALUES = """__kernel void k(__global float* o, __global const float8* a, __global const float* b, __global int* n) {
  float8 v = a[1]; float8 w = vload8(1, b); v += w * 2.0f; float4 h = v.hi + v.lo;
  o[0] = h.x; o[1] = v.s7; o[2] = v.even.w; o[3] = v.s246.y; v.s13 = (float2)(-1.0f, -2.0f); v.odd *= 3.0f; o[4] = v.s1; o[5] = v.s3;
  v.hi.lo = (float2)(9.0f); o[6] = v.s5; v++; o[7] = v.s0; vstore8(max(v, 3.0f), 1, o);
  float16 z = (float16)(v, w); o[16] = z.sf; o[17] = z.odd.s0; z = z.s76543210fedcba98; o[18] = z.s0; o[19] = clamp(z, 0.0f, 4.0f).hi.s7;
  int8 m = convert_int8(w) << 1; int8 t = m > (int8)(20); n[0] = m.s7; n[1] = t.s0 + t.s7; n[2] = any(t); n[3] = all(t);
  int8 q = select(m, (int8)(7), t); n[4] = q.s0; n[5] = q.s7; q = t.s7 ? q : m; n[6] = q.s7; q = ~q; n[7] = q.s0;
  uint4 y = as_uint4(convert_uchar16(as_uchar16((uint4)(7u, 117835012u, 0u, 1u)))); n[8] = (int)y.s1; uchar16 u = as_uchar16((uint4)(0u, 0u, 4278255360u, 0u)) + (uchar16)(2); n[9] = u.sb; n[10] = as_uint8(w).s0 == 0x41000000u; ushort8 r = convert_ushort8_sat(m - 20); n[11] = r.s0; n[12]=popcount(m).s7;
}"""
FORMS = """typedef float8 real8;
typedef struct { float t; float8 m; real8 r[2]; } S;
__constant float8 T = (float8)(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f);
__constant int8 U[2] = { (int8)(1), (int8)(0, 1, 2, 3, 4, 5, 6, 7) };
real8 f(real8 a, __global const float8* p, float s) { float8 r[2]; r[0] = a * p[3]; r[1] = 1.0f; r[1].s7 = s; S q; q.m = T; q.m.hi = -r[0].lo; for (int i = 0; i < 2; i++) { r[i] += (float8)(1.0f); } return a.s7 > 1.0f ? r[0] : q.m; }
void g(float8* p) { (*p).s1 = 2.0f; p->s2 = 3.0f; *p = *p + 1.0f; }
__kernel void k(__global float8* o, __global const float8* a, __global S* s, float8 c, __local float8* tmp, __global const half* h, __global int* n) {
  size_t i = get_global_id(0); float8 b = {1,2,3,4,5,6,7,8}; g(&b); float16 z = 0; z.lo = b;
  tmp[0] = b; o[i] = f(b, a, 2.0f) + c + convert_float8(U[1]) + tmp[0]; s[i].m = b; s[i].r[1] *= 2.0f; o[i].s3 = z.s1;
  float8 e = vload_half8(0, h); if (b.s0 > 1 && all(e == b)) { b -= e; } else b = e; do { b *= 2; } while (b.s1 < 3); o[i + 1] = mix(b, e, 0.5f) + fabs(sin(b));
  switch ((int)b.s1) { case 1: b = e; break; default: b++; } o[i + 2] = b; n[0] = isnan(b).s3; uint8 w = (uint8)(5) >> 1; n[1] = w.s2; n[2] = sizeof(float8); n[3] = sizeof(b); float4 k4 = (float4)(b.s01, b.s67); o[i+3].lo = k4;
}
"""
WRITING = """__kernel void k(__global float* o, __global int* n) { float8 a = (float8)(0.5f, 1.25f, 2.0f, -1.5f, 4.0f, 5.5f, 6.0f, 7.75f); float8 w; float8 f = fract(a, &w); o[0] = f.s7; o[1] = w.s7; float16 c; float16 s = sincos((float16)(a, a), &c); o[2] = s.se; o[3] = c.se; int8 e; f = frexp(a, &e); n[0] = e.s7; int8 q; f = remquo(a, (float8)(2.0f), &q); n[1] = q.s6; o[4] = f.s7; }
"""
TARGETS = (
    "metal",
    "directx",
    "opengl",
    "vulkan",
    "wgsl",
    "slang",
    "cuda",
    "hip",
    "mojo",
    "opencl",
)


@pytest.mark.parametrize("target", ("vulkan", "opengl", "wgsl", "slang"))
def test_operators_selections_and_functions(tmp_path, target):
    count = [float(x) for x in range(16)]
    buffers = [
        ("f", [0.0] * 24),
        ("f", [x * 10 for x in count]),
        ("f", count),
        ("i", [0] * 13),
    ]
    floats, _a, _b, integers = kernel_values(
        tmp_path, VALUES, target, buffers, 1, ".cl"
    )
    assert floats[:8] == [240.0, 180.0, 168.0, 144.0, -3.0, -6.0, 9.0, 97.0]
    # vstore8 of the vector with every component at least 3.
    assert floats[8:16] == [97.0, 3.0, 121.0, 3.0, 10.0, 10.0, 169.0, 541.0]
    assert floats[16:20] == [15.0, -2.0, 541.0, 4.0]
    assert integers == [30, -1, 1, 0, 16, 7, 7, -17, 0x07060504, 1, 1, 0, 4]


def test_functions_that_write_through_a_pointer(tmp_path):
    buffers = [("f", [0.0] * 5), ("i", [0] * 2)]
    floats, integers = kernel_values(tmp_path, WRITING, "vulkan", buffers, 1, ".cl")
    expected = [0.75, 7.0, math.sin(6.0), math.cos(6.0), -0.25]
    assert floats == pytest.approx(expected, abs=1e-6)
    assert integers == [3, 3]


@pytest.mark.parametrize("target", TARGETS)
def test_declarations_statements_and_members_translate(tmp_path, target):
    path = tmp_path / "kernel.cl"
    path.write_text(FORMS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "cgl_float8" in code


def test_unknown_functions_of_wide_vectors_are_refused(tmp_path):
    path = tmp_path / "kernel.cl"
    path.write_text(
        "__kernel void k(__global float8* o, __global uint8* m) { o[0] = shuffle(o[1], m[0]); }"
    )
    with pytest.raises(
        OpenCLVectorComponentUnsupportedError, match="'shuffle' takes a vector of 8"
    ):
        crosstl.translate(str(path), backend="metal", format_output=False)


def test_structures_in_buffers_keep_the_opencl_layout(tmp_path):
    # A float8 is aligned to 32 bytes, so ``b`` is at byte 32 and the next element at byte 96 (OpenCL C, 6.1.5).
    source = """typedef struct { float a; float8 b; float c; } T;
__kernel void k(__global float* o, __global const T* t) { o[0] = t[1].a; o[1] = t[1].b.s7; o[2] = t[1].c; }"""
    buffers = [("f", [0.0] * 3), ("f", [float(i) for i in range(48)])]
    out, _elements = kernel_values(tmp_path, source, "vulkan", buffers, 1, ".cl")
    assert out == [24.0, 39.0, 40.0]
