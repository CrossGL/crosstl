"""Programs with doubles in every place a program can hold one, on targets that have no double type.

Each one gives what the same program gives with the native doubles of OpenGL output.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

import pytest

import crosstl
from crosstl.translator.semantics.software_doubles import DoubleUnsupportedError
from tools.coverage import validators

from .double_values import assert_same_values, has_no_double, values

GLSL = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer O { double o[]; };
layout(std430, binding = 1) readonly buffer A { double a[]; };
"""
ITEMS = [1.5, -2.25, 0.7, 3.1, -0.3, 8.125, 2.0, -5.5]


def _glsl(tmp_path, declarations, body, outputs, items=ITEMS):
    source = f"{GLSL}{declarations}\nvoid main() {{\n{body}\n}}\n"
    buffers = [("d", [9.0] * outputs), ("d", items)]
    assert_same_values(tmp_path, source, buffers, 1, ".comp")


def _cuda(tmp_path, declarations, body, outputs, items=ITEMS):
    source = (
        f"{declarations}\n__global__ void k(double* o, const double* a) {{\n"
        f"    int i = blockIdx.x;\n{body}\n}}\n"
    )
    buffers = [("d", [9.0] * outputs), ("d", items)]
    assert_same_values(tmp_path, source, buffers, 1)


def test_matrices(tmp_path):
    declarations = """
const dmat2x3 K = dmat2x3(1.5lf, 2.0lf, -3.0lf, 0.25lf, 5.0lf, 6.0lf);
struct S { dmat3 m; double k; dmat2 q[2]; };
dmat3 twice(in dmat3 m) { m *= 2.0lf; return m; }
void bump(inout dmat2x3 m, out dvec3 last) { m[1] += dvec3(1.0lf, 2.0lf, 3.0lf); last = m[1]; m[0][2] = 7.0lf; }
"""
    body = """
    double x = a[0], y = a[1];
    dmat3 m = dmat3(x, y, 1.0lf, 2.0lf, x + y, 3.0lf, 0.5lf, 0.25lf, y);
    dmat3 n = transpose(m) + m * 2.0lf - dmat3(1.0lf);
    dmat3 p = m * n;
    o[0] = p[0][0] + p[1][2];
    dvec3 w = dvec3(x, y, 2.0lf);
    o[1] = (w * m).y;
    o[2] = (m * w).z;
    dmat2x3 k = K;
    dvec3 last;
    bump(k, last);
    o[3] = k[0][2] + last.z * k[1].y;
    dmat2 z = transpose(k) * k;
    o[4] = z[1][0] / y;
    o[5] = dmat3(mat3(m))[1][1];
    o[6] = m == n ? 1.0lf : 0.0lf;
    o[7] = m == dmat3(m) ? 1.0lf : 0.0lf;
    S q;
    q.m = twice(m);
    q.k = y;
    q.q[0] = dmat2(3.0lf);
    q.q[1] = dmat2(dvec2(x), dvec2(y, 1.0lf));
    q.q[int(a[6]) & 1][1].x += q.k;
    o[8] = q.m[1][1] + q.q[1][1][0] + q.q[0][1].x;
    o[9] = outerProduct(dvec2(x, y), w)[2][1];
    o[10] = determinant(dmat2(x, 1.0lf, y, 3.0lf));
"""
    _glsl(tmp_path, declarations, body, 11)


def test_vectors_and_structures(tmp_path):
    declarations = """
struct S { double d; dvec2 e; int k; };
struct N { S s; float f; };
const double T[3] = double[3](1.0lf, 0.1lf, 3.0lf);
shared double sh[4];
void change(inout double x, inout dvec2 y) { x += 1.0lf; y *= 2.0lf; }
"""
    body = """
    double l[2][2];
    l[1][0] = T[int(a[6]) & 1];
    l[0][1] = 2.0lf;
    sh[1] = l[1][0] + l[0][1];
    barrier();
    o[0] = sh[1];
    dvec4 v = dvec4(a[0], a[1], a[2], a[3]);
    change(v.y, v.zw);
    v.zx = v.xy;
    o[1] = v.x; o[2] = v.y; o[3] = v.z; o[4] = v.w;
    v[int(a[6])] += 0.5lf;
    v.y++;
    o[5] = v.x-- + v.x;
    S p = S(a[0], dvec2(a[1]), 3);
    S q = p;
    o[6] = p == q ? 1.0lf : 2.0lf;
    q.e.y = a[2];
    N u = N(p, 1.0), w = N(q, 1.0);
    o[7] = u != w ? 1.0lf : 0.0lf;
    change(q.d, q.e);
    o[8] = q.d + q.e.x * q.e.y;
    bvec3 less = lessThan(v.xyz, v.yzw);
    o[9] = double(less.x) + 2.0lf * double(less.y) + 4.0lf * double(less.z);
    dvec3 m = mix(v.xyz, v.zzz, less);
    o[10] = dot(m, v.xyz) + length(dvec2(3.0lf, 4.0lf));
"""
    _glsl(tmp_path, declarations, body, 11)


def test_a_structure_is_equal_when_its_members_are(tmp_path):
    """Not when its bits are: ``0.0`` equals ``-0.0`` and a NaN equals nothing."""
    declarations = "struct S { double d; int k; };"
    body = """
    S zero = S(a[0], 1), minus = S(a[1], 1), none = S(a[2], 1);
    o[0] = zero == minus ? 1.0lf : 0.0lf;
    o[1] = none == none ? 1.0lf : 0.0lf;
"""
    items = [0.0, -0.0, math.nan]
    _glsl(tmp_path, declarations, body, 2, items)


def test_constants_and_globals(tmp_path):
    source = """
StructuredBuffer<double> a : register(t0);
RWStructuredBuffer<double> o : register(u1);
static const double D = 0.25L * 3.0L;
static double S = 2.5L + D;
static double T[2] = {D * 1.5L, 1.0L};
double get(int i) { return S * D + T[i]; }
void bump(inout double x) { x += 0.5L; }
[numthreads(1, 1, 1)] void main() {
    o[0] = a[0] * D;
    o[1] = get(0);
    T[1] += a[1];
    bump(S);
    o[2] = get(1);
    o[3] = S;
}
"""
    buffers = [("d", [0.75, -2.5]), ("d", [9.0] * 4)]
    assert_same_values(tmp_path, source, buffers, 1, ".hlsl")


def test_a_computed_constant(tmp_path):
    declarations = """
const double ROOT = sqrt(0.5);
const double TURN = 2 * M_PI;
const double BOTH = ROOT * TURN;
__device__ double scaled(double x) { return x * BOTH; }
"""
    body = "o[0] = scaled(a[0]); o[1] = ROOT; o[2] = TURN + M_E; o[3] = M_PI_2 * a[1];"
    _cuda(tmp_path, declarations, body, 4)


def test_the_sign_of_a_literal(tmp_path):
    body = """
    o[0] = -0; o[1] = -0.0; o[2] = -1u; o[3] = -3; o[4] = a[0] + -1u; o[5] = -(-0.0f);
    o[6] = (double)(3u - 5u);
"""
    _cuda(tmp_path, "", body, 7)


@pytest.mark.parametrize("target", ["opengl", "metal", "wgsl", "gles"])
def test_functions_named_like_the_ones_that_the_helpers_call(tmp_path, target):
    if not validators.available("wgsl" if target == "wgsl" else "glsl"):
        pytest.skip("needs the target validator")
    source = """
__device__ int max(int a, int b) { return 7; }
__device__ int findMSB(unsigned x) { return 3; }
__device__ unsigned clz(unsigned x) { return 4; }
__device__ int f64(int x) { return x + 1; }
__device__ double cgl_double_add(double a, double b) { return a - b; }
__global__ void k(double* o, const double* a) {
    int i = blockIdx.x;
    o[0] = a[0] + a[1] * a[2];
    o[1] = max(1, 2) + findMSB(1u) + clz(1u) + f64(5);
    o[2] = cgl_double_add(a[0], a[1]);
    o[3] = a[3] + (double)(float)a[0];
}
"""
    # Explicitly split arithmetic must round twice on every target.
    split = source.replace(
        "a[0] + a[1] * a[2]", "__dadd_rn(a[0], __dmul_rn(a[1], a[2]))"
    )
    buffers = [("d", [9.0] * 4), ("d", ITEMS)]
    x, y, z = ITEMS[:3]
    other = [20.0, x - y, ITEMS[3] + x]
    split_result = [[x + y * z, *other], ITEMS]
    fused = float(Fraction(x) + Fraction(y) * Fraction(z))
    fused_result = [[fused, *other], ITEMS]
    assert split_result != fused_result
    assert values(tmp_path, split, target, buffers, 1, ".cu") == split_result
    if target == "opengl":
        # Ordinary OpenGL arithmetic may contract. A user function name
        # must not change the result with either rounding choice.
        renamed = source.replace("f64(", "my_integer(")
        reference = values(tmp_path, renamed, target, buffers, 1, ".cu")
        assert reference in (split_result, fused_result)
        assert values(tmp_path, source, target, buffers, 1, ".cu") == reference
    else:
        # CUDA rounds the exact sum once, independently of the OpenGL driver.
        assert values(tmp_path, source, target, buffers, 1, ".cu") == fused_result


def test_overloads_by_the_type_of_64_bits(tmp_path):
    declarations = """
__device__ double pick(double x) { return x * 0.5; }
__device__ double pick(unsigned long long x) { return 100.0 + x; }
__device__ double pick(long long x) { return 200.0 + x; }
__device__ double pick(float x) { return 300.0 + x; }
"""
    body = """
    o[0] = pick(a[0]); o[1] = pick(3ull); o[2] = pick(-3ll); o[3] = pick(1.5f);
"""
    _cuda(tmp_path, declarations, body, 4)


def test_the_bits_of_a_double(tmp_path):
    body = """
    double x = a[0];
    long long bits = *(long long*)&x;
    o[0] = (double)bits;
    bits ^= 1ll << 63;
    o[1] = *(double*)&bits;
    double* p = &x;
    p[0] = a[1];
    *p += 0.25;
    o[2] = x;
    double y = x++;
    o[3] = y * x--;
    o[4] = ++x;
"""
    _cuda(tmp_path, "", body, 5)


def test_a_copy_keeps_the_payload_of_a_nan(tmp_path):
    """A value that is only moved is moved as it is: no function computes with it."""
    source = """
struct Pair { double a, b; };
__device__ double same(double x) { return x; }
__global__ void k(const double* a, double* o) {
    int i = blockIdx.x;
    Pair p = {a[i], i ? a[i] : a[0]};
    o[2 * i] = same(p.a);
    o[2 * i + 1] = p.b;
}
"""
    path = tmp_path / "copy.cu"
    path.write_text(source)
    for target in ("metal", "wgsl", "gles"):
        code = crosstl.translate(str(path), target, format_output=False)
        assert has_no_double(code) and "cgl_double_" not in code


def test_lists_and_variables_without_a_type(tmp_path):
    source = """
shader P { compute {
    layout(local_size_x = 1) in;
    buffer double* o;
    buffer double* a;
    void main() {
        let r = 1.5lf;
        let s = a[0];
        let t = s * r + 2;
        dvec3 v = {a[1], t};
        o[0] = t; o[1] = v.x + v.y; o[2] = v.z; o[3] = r;
    }
} }
"""
    buffers = [("d", [9.0] * 4), ("d", ITEMS)]
    assert_same_values(tmp_path, source, buffers, 1, ".cgl")


@pytest.mark.parametrize("target", ["metal", "wgsl", "gles"])
@pytest.mark.parametrize("scalar", ["__half", "__nv_bfloat16"])
def test_conversions_to_a_16_bit_float_round_once(tmp_path, scalar, target):
    """The middle of two 16-bit floats, and the double just above it, which is the middle as a ``float``."""
    source = f"""
__global__ void k(const double* a, double* o) {{
    int i = blockIdx.x;
    {scalar} x = a[i];
    o[2 * i] = (double)x * 2.0;
    o[2 * i + 1] = a[i] + a[i];
}}
"""
    fraction = 10 if scalar == "__half" else 7
    middle = 1 + 2.0 ** -(fraction + 1)
    step = 2.0**-fraction
    items = [middle, middle + 2.0**-40, 1 + 3 * (middle - 1), -3.0]
    expected = [2.0, 2 * (1 + step), 2 * (1 + 2 * step), -6.0]
    if not validators.available("wgsl" if target == "wgsl" else "glsl"):
        pytest.skip("no compiler for the output")
    buffers = [("d", items), ("d", [9.0] * 8)]
    found = values(tmp_path, source, target, buffers, 4, ".cu")[1]
    assert found[::2] == expected
    assert found[1::2] == [2 * item for item in items]


@pytest.mark.parametrize("target", ["metal", "wgsl", "gles"])
@pytest.mark.parametrize("call", ["atomicAdd", "atomicMax"])
def test_an_atomic_on_a_double_is_refused(tmp_path, target, call):
    """None of the three has a 64-bit compare and exchange that a loop could build one from."""
    path = tmp_path / "k.cu"
    path.write_text(f"__global__ void k(double* o, double x) {{ {call}(o, x); }}")
    with pytest.raises(DoubleUnsupportedError, match=call) as caught:
        crosstl.translate(str(path), target, format_output=False)
    assert caught.value.target == target


def test_a_specialization_constant_is_given_as_its_bits(tmp_path):
    path = tmp_path / "s.cgl"
    path.write_text("""
shader P {
    const double shift @constant_id(2) = 0.5;
    compute {
        layout(local_size_x = 1) in;
        buffer float* o;
        void main() { o[0] = float(shift * 3.0); }
    }
}
""")
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert has_no_double(code)
    assert "[[function_constant(2)]]" in code
    assert "4602678819172646912ul" in code


def test_kernels_of_one_file_have_arguments_of_their_own(tmp_path):
    """``out`` is a double in one kernel, a float and a bfloat16 in the others."""
    source = "".join(f"""
__global__ void k_{name}(const float* a, {scalar}* out) {{
    int i = threadIdx.x;
    out[i] = {scalar}(a[i] / 3.0f);
}}
""" for name, scalar in [("d", "double"), ("f", "float"), ("b", "__nv_bfloat16")])
    path = tmp_path / "kernels.cu"
    path.write_text(source)
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert has_no_double(code)
    assert re.findall(r"out\w*\[i\] = (.*);", code) == [
        "cgl_double_from_float(a[i] / 3.0)",
        "float(a[i] / 3.0)",
        "bfloat(a[i] / 3.0)",
    ]
