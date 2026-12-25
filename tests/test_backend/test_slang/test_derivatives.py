"""Slang's automatic differentiation, forward (``fwd_diff``) and backward (``bwd_diff``).

The expected values are those the SPIR-V of Slang's own compiler gives, or where that compiler stops with an error, the
forward and the backward derivative must agree.
"""

import struct

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from tests.test_translator.test_memory_views import _results

SHADING = """struct Mat : IDifferentiable { float3 albedo; float rough; no_diff int id; }
struct Ray { float3 o; float t; }
interface IBrdf { [Differentiable] float eval(float3 n, float3 l); }
struct Lambert : IBrdf, IDifferentiable { float k; [Differentiable] float eval(float3 n, float3 l) { return k * max(dot(n, l), 0.0) + helper(k); } [Differentiable] float helper(float q) { return q * q; } }
[Differentiable] float shade(Mat m, float3 n, no_diff float3 l) { float3 h = normalize(n + l); float s = pow(saturate(dot(h, n)), 8.0 * m.rough); return dot(m.albedo, float3(0.2, 0.7, 0.1)) * s + length(m.albedo) * m.id; }
[Differentiable] T generic<T : IBrdf>(T t, float3 n) { return t; }
[Differentiable] float useB<B : IBrdf>(B b, float3 n) { return b.eval(n, float3(0, 0.6, 0.8)); }
[Differentiable] void split(float x, out float a, inout float b) { a = x * x; b = b * a + x; if (b > 10) return; b += 1; }
[Differentiable] float flow(float x, int n) { float acc = 1; float tab[3] = { x, x * 2, 1 }; [MaxIters(8)] for (int i = 0; i < n; i++) { if (i == 3) continue; acc *= tab[i % 3]; if (acc > 100) break; } float a, b = x; split(acc, a, b); tab[1] += a; float2 v = float2(x, 2 * x); v.yx = v * 2; v.x -= b; return acc + a + b + tab[1] + dot(v, v) + (x > 1 ? exp(-x) : x / (1 + x)); }
[Differentiable] float3 mats(float3 v, float s) { float3x3 m = float3x3(v, v * s, float3(1, s, 0)); float3 r = mul(m, v) + mul(v, transpose(m)); m[1] = r; m[2][0] = s; return mul(mul(m, m), r) / s + reflect(v, r) * clamp(s, 0.0, 1.0) + cross(v, r) + lerp(v, r, s) + m[1]; }
float dfw(float x) { return cos(x); }
[ForwardDerivative(d_my)] float my(float x) { return floor(x * 10); }
DifferentialPair<float> d_my(DifferentialPair<float> x) { return diffPair(my(x.p), 10 * x.d); }
[ForwardDifferentiable] float callsMy(float x) { return my(x * x) * x + no_diff(sin(x)) + detach(x) * x; }
[Differentiable] float twiceD(float x) { return x * sin(x * x); }
"""

FORWARD = """RWStructuredBuffer<float> o;
[shader("compute")][numthreads(1,1,1)] void main() {
  float x = 1.5; float3 n = float3(0.1, 0.9, 0.3), dn = float3(0.5, -0.25, 1);
  Mat m = { float3(0.3, 0.5, 0.7), 0.4, 2 }; Mat.Differential dm; dm.albedo = float3(1, 2, 3); dm.rough = 0.5;
  var r = fwd_diff(shade)(diffPair(m, dm), diffPair(n, dn), float3(0, 0.6, 0.8)); o[0] = r.p; o[1] = r.d;
  Lambert b = { 0.75 }, db = { 2 }; let u = fwd_diff(useB<Lambert>)(b, diffPair(n, dn)); o[2] = u.p; o[3] = u.d;
  var f = fwd_diff(flow)(diffPair(x, 1.0), 6); o[4] = f.p; o[5] = f.d;
  var g = fwd_diff(mats)(diffPair(n, dn), diffPair(0.7, 0.1)); o[6] = g.p.x; o[7] = g.p.y; o[8] = g.d.x; o[9] = g.d.y; o[10] = g.d.z;
  o[11] = fwd_diff(callsMy)(diffPair(x, 1.0)).d;
  DifferentialPair<float> sa, sb = diffPair(x, 0.5); fwd_diff(split)(diffPair(x, 1.0), sa, sb); o[12] = sa.d; o[13] = sb.d; o[14] = sb.p;
  var hh = fwd_diff(fwd_diff(twiceD))(diffPair(diffPair(x, 1.0), diffPair(1.0, 0.0))); o[15] = hh.d.d;
}
"""

BACKWARD = """RWStructuredBuffer<float> o;
[shader("compute")][numthreads(1,1,1)] void main() {
  float x = 1.5; float3 n = float3(0.1, 0.9, 0.3);
  Mat m = { float3(0.3, 0.5, 0.7), 0.4, 2 };
  { var pm = diffPair(m); var pn = diffPair(n); bwd_diff(shade)(pm, pn, float3(0, 0.6, 0.8), 1.5); o[0] = pm.d.albedo.x; o[1] = pm.d.albedo.z; o[2] = pm.d.rough; o[3] = pn.d.x; o[4] = pn.d.y; }
  { Lambert b = { 0.75 }; var pn = diffPair(n); bwd_diff(useB<Lambert>)(b, pn, 1.0); o[5] = pn.d.y; }
  { var p = diffPair(x); bwd_diff(flow)(p, 6, 1.0); o[6] = p.d; p = diffPair(0.5); bwd_diff(flow)(p, 5, 1.0); o[7] = p.d; }
  { var pn = diffPair(n); var ps = diffPair(0.7); bwd_diff(mats)(pn, ps, float3(1, 2, 3)); o[8] = pn.d.x; o[9] = pn.d.y; o[10] = pn.d.z; o[11] = ps.d; }
  { var px = diffPair(x); var pb = diffPair(x, 0.5); bwd_diff(split)(px, 2.0, pb); o[12] = px.d; o[13] = pb.d; o[14] = pb.p; }
  { var px = diffPair(x); bwd_diff(twiceD)(px, 2.0); o[15] = px.d; }
}
"""

CONTROL = """struct P : IDifferentiable { float2 a; float b[3]; }
interface IFoo : IDifferentiable { [Differentiable] float f(float x); }
struct A : IFoo { float k; [Differentiable] float f(float x) { return x * x * k; } }
struct Acc : IDifferentiable { float s; [Differentiable][mutating] void put(float x) { s = s * x + x; } }
[Differentiable] float sw(float x, int k) { float r = 0; switch (k) { case 0: r = x; case 1: r += x * x; break; case 2: { if (x > 1) break; r = 3 * x; break; } case 3: return x * x * x; default: r = sin(x); } return r * 2; }
[Differentiable] float loops(float x, int n) { float s = 0; [MaxIters(4)] for (int i = 0; i < n; i++) { for (int j = 0; j < 3; j++) { if (i + j == 4) break; float y = x * (i + 1); s = s * 0.5 + sin(y) * s + y * j; if (s > 50) return s * x; } s += x; } return s; }
[Differentiable] float whiles(float x) { float y = x; int c = 0; [MaxIters(6)] while (y < 20) { y *= x; c++; } [MaxIters(5)] do { y -= x * 0.5; c--; } while (c > 1); return y * c; }
[Differentiable] P mk(float x, float2 v) { P p; p.a = v * x; for (int i = 0; i < 3; i++) p.b[i] = x * i + v.x; p.b[1] *= p.a.y; return p; }
[Differentiable] float useP(P p) { float s = 0; for (int i = 0; i < 3; i++) s += p.b[i] * p.b[i] * (i + 1); return s * p.a.x + p.a.y; }
[Differentiable] float both(float x, float2 v) { P p = mk(x, v); P q = p; q.b[0] = 2; Acc acc = { 1 }; acc.put(x); acc.put(v.x); return useP(p) + useP(q) + acc.s; }
[Differentiable] float math(float x, float y) { float a = pow(x, y) + atan2(x, y) + max(x, y) + min(x, y) + clamp(x, 0.5, y) + lerp(x, y, x * y) + sqrt(x) + rsqrt(y) + log(x) + log2(y) + exp2(x) + tan(x) + tanh(y) + asin(x * 0.3) + acos(y * 0.2) + atan(x) + sinh(x) + cosh(y) + frac(x) + abs(-y) + fmod(x, y) + rcp(x) + saturate(x * 0.2) + no_diff step(x, y) + sign(x) + radians(x) + degrees(y) + mad(x, y, x) + no_diff smoothstep(0.0, 4.0, x); return a; }
[Differentiable] float vecs(float3 a, float3 b) { float3 c = normalize(a) * length(b) + refract(normalize(a), normalize(b), 0.7) + cross(a, b).zyx; c.xz *= a.y; float4 q = float4(c, b.x); q.w += distance(a, b); float3x3 m = float3x3(a, b, c); m[1].y += a.z; float3 w = mul(m, a) + mul(b, m) + m[2]; return dot(w, q.xyz) * q.w + determinant(m) + dot(max(a, 0.2), min(b, a)) + dot(a.xxy, b) + (any(a > b) ? a.x : b.y); }
[Differentiable] void multi(float x, float y, out float s, out float2 p, inout float z) { s = x * y; p = float2(s, z); z *= y; p.x += z; }
[Differentiable] float inner(float x, float y) { float s; float2 p; float z = x; multi(x, y, s, p, z); return s * p.x + p.y * z; }
[Differentiable] half hf(half x, float y) { half2 h = half2(x, half(y)); return h.x * h.y * x; }
[BackwardDerivative(cb)] float cust(float x) { return x * x; }
void cb(inout DifferentialPair<float> x, float d) { x = diffPair(x.p, 100 * d); }
[Differentiable] float usec(float x) { return cust(x * 2) + x; }
[Differentiable] float cond(float x) { return x > 0 && x < 9 ? (x > 2 ? x * x : sqrt(x)) : log(x); }
"""

CONTROL_BACKWARD = """RWStructuredBuffer<float> o;
[shader("compute")][numthreads(1,1,1)] void main() {
  { var p = diffPair(1.2); bwd_diff(loops)(p, 4, 1.0); o[1] = p.d; p = diffPair(3.0); bwd_diff(loops)(p, 3, 1.0); o[2] = p.d; }
  { var p = diffPair(1.7); bwd_diff(whiles)(p, 1.0); o[3] = p.d; }
  { var p = diffPair(1.7); var v = diffPair(float2(0.4, -1.1)); bwd_diff(both)(p, v, 1.0); o[4] = p.d; o[5] = v.d.x; o[6] = v.d.y; }
  { var p = diffPair(1.7); var q = diffPair(2.3); bwd_diff(math)(p, q, 1.0); o[7] = p.d; o[8] = q.d; }
  { var p = diffPair(float3(0.3, 0.6, -0.2)); var q = diffPair(float3(0.1, 1.2, 0.4)); bwd_diff(vecs)(p, q, 1.0); o[9] = p.d.x; o[10] = p.d.y; o[11] = q.d.x + q.d.z; }
  { var p = diffPair(1.7); var q = diffPair(2.3); bwd_diff(inner)(p, q, 1.0); o[12] = p.d; o[13] = q.d; }
  { var p = diffPair(1.7); bwd_diff(usec)(p, 1.0); o[14] = p.d; p = diffPair(1.7); bwd_diff(cond)(p, 1.0); o[14] += p.d; }
  { var p = diffPair(1.5); var a = diffPair(A(2.0)); o[15] = fwd_diff(vecs)(diffPair(float3(0.3, 0.6, -0.2), float3(1, 2, 3)), diffPair(float3(0.1, 1.2, 0.4), float3(0.5, -1, 0.25))).d; }
}
"""

BOTH_WAYS = """RWStructuredBuffer<float> o;
[shader("compute")][numthreads(1,1,1)] void main() {
  for (int i = 0; i < 5; i++) { var p = diffPair(0.7); bwd_diff(sw)(p, i, 1.0); o[2 * i] = p.d; o[2 * i + 1] = fwd_diff(sw)(diffPair(0.7, 1.0), i).d; }
  { var p = diffPair(half(0.7)); var q = diffPair(2.0); bwd_diff(hf)(p, q, half(1.0)); o[10] = p.d; o[11] = q.d; o[12] = fwd_diff(hf)(diffPair(half(0.7), half(1)), diffPair(2.0, 0.0)).d; o[13] = fwd_diff(hf)(diffPair(half(0.7), half(0)), diffPair(2.0, 1.0)).d; }
  { var p = diffPair(diffPair(1.2, 1.0), diffPair(0.0, 0.0)); bwd_diff(fwd_diff(loops))(p, 3, diffPair(0.0, 1.0)); o[14] = p.d.p; o[15] = fwd_diff(fwd_diff(loops))(diffPair(diffPair(1.2, 1.0), diffPair(1.0, 0.0)), 3).d.d; }
}
"""

SECOND_ORDER = """RWStructuredBuffer<float> o;
[shader("compute")][numthreads(1,1,1)] void main() {
  { var p = diffPair(diffPair(1.2, 0.0), diffPair(1.0, 0.0)); fwd_diff(bwd_diff(loops))(p, 3, diffPair(1.0, 0.0)); o[0] = p.d.d; o[1] = p.p.d;
   o[2] = fwd_diff(loops)(diffPair(1.2, 1.0), 3).d; }
}
"""

TARGETS = ["vulkan", "wgsl", "opengl", "directx", "slang"]


def values(tmp_path, target, source):
    words, *_ = _results(tmp_path, target, source, ".slang", [[0] * 16])
    return struct.unpack("<16f", struct.pack("<16I", *words))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "source, expected",
    [
        (
            SHADING + FORWARD,
            (2.17361, 9.06634, 1.1475, 0.4875, 79567.9, 732374.0, 9.89132, 22.2874)
            + (-0.197831, 20.8871, 3.32891, 68.5707, 3.0, 6.625, 5.875, -16.1576),
        ),
        (
            SHADING + BACKWARD,
            (1.20758, 2.4149, -0.410642, 0.151055, 1.66679, 0.45, 732374.0, 19.6319)
            + (74.7342, 259.286, 75.7623, 32.5524, 8.75, 1.125, 1.5, -4.09742),
        ),
        (
            CONTROL + CONTROL_BACKWARD,
            (0.0, 3.42869, -61.3132, 83.1914, 210.907, 335.126, -72.8655, 77.4029)
            + (72.7511, 6.09322, 3.37563, 3.03183, 43.792, 29.478, 201.383, 8.23409),
        ),
    ],
    ids=["forward", "backward", "control-flow"],
)
def test_derivatives_match_slangc(tmp_path, target, source, expected):
    assert values(tmp_path, target, source) == pytest.approx(expected, rel=2e-5)


@pytest.mark.parametrize("target", ["vulkan", "wgsl"])
def test_backward_and_forward_derivatives_agree(tmp_path, target):
    """Fallthrough, exits from nested loops, half values and the backward derivative of a forward one."""
    found = values(tmp_path, target, CONTROL + BOTH_WAYS)
    assert found[:10:2] == pytest.approx(found[1:10:2], rel=1e-5)
    assert found[:10:2] == pytest.approx((4.8, 2.8, 6.0, 1.47, 1.529684), rel=1e-5)
    assert found[10:12] == pytest.approx(found[12:14], rel=1e-3)
    assert found[14] == pytest.approx(found[15], rel=1e-5)


def test_forward_derivative_of_a_backward_one(tmp_path):
    found = values(tmp_path, "vulkan", CONTROL + SECOND_ORDER)
    assert found[0] == pytest.approx(273.4135, rel=1e-5)
    assert found[1] == pytest.approx(found[2], rel=1e-5)


def translated(tmp_path, declarations, body):
    source = tmp_path / "derivative.slang"
    source.write_text(
        f"{declarations}\nRWStructuredBuffer<float> o;\n"
        f"[numthreads(1,1,1)] void main() {{ {body} }}\n"
    )
    return crosstl.translate(str(source), backend="cgl")


def test_no_code_is_written_for_a_value_no_derivative_reads(tmp_path):
    code = translated(
        tmp_path,
        "[Differentiable] float f(float x) { float y = x * x; return 3 * y; }",
        "var p = diffPair(2.0); bwd_diff(f)(p, 1.0); o[0] = p.d;",
    )
    body = code[code.index("void f_bwd") :].split("}")[0]
    assert "3 * x" not in body
    assert "dp_x.d = " in body


@pytest.mark.parametrize(
    "declarations, reason",
    [
        (
            "[Differentiable] float f(float x) { float y = x; int i = 0; while (i < int(o[1])) { y *= x; i++; } return y; }",
            "MaxIters",
        ),
        ("[Differentiable] float f(float x);", "no body"),
    ],
)
def test_functions_without_a_backward_derivative_are_refused(
    tmp_path, declarations, reason
):
    with pytest.raises(SlangImportRefused, match=reason):
        translated(
            tmp_path,
            declarations,
            "var p = diffPair(2.0); bwd_diff(f)(p, 1.0); o[0] = p.d;",
        )
