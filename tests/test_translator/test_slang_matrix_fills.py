"""Numbers and matrices of another element type that Slang converts to a matrix by itself."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = """
[[vk::binding(0)]] RWStructuredBuffer<float> o;
float sum(float2x2 m) { return m[0][0] + 2 * m[0][1] + 4 * m[1][0] + 8 * m[1][1]; }
float isum(int2x2 m) { return m[0][0] + 2 * m[0][1] + 4 * m[1][0] + 8 * m[1][1]; }
"""
MAIN = """
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  float a = o[16]; int n = int(o[17]) + 2;
"""
DECLARED = """
struct M { float2x2 m; int2x2 i; float2x2 many[2]; float2x3 wide; };
typealias F23 = float2x3;
static const matrix<float, 2, 3> G = 1.5;
groupshared float2x2 shared_[2];
float sum3(F23 m) { return dot(m[0], float3(1, 2, 4)) + dot(m[1], float3(8, 16, 32)); }
float pick(float x) { return x; }
float pick(float2x2 x) { return 100 * sum(x); }
void fill(out float2x2 m, float v) { m = v; }
F23 made(bool c, float v) { if (c) return v; return c ? v : 2 * v; }
"""
STORED = """
  M s; s.m = a; s.i = n; s.many[0] = 1; s.many[1] = a; s.wide = n;
  o[0] = sum(s.m); o[1] = isum(s.i); o[2] = sum(s.many[1]) + sum(s.many[id.x]); o[3] = sum3(s.wide);
  const float2x2 x = 1, y = a; o[4] = sum(x) + 10 * sum(y);
  o[5] = sum3(G); shared_[0] = a; shared_[1] = 3; o[6] = sum(shared_[id.x + 1]) + sum(shared_[0]);
  o[7] = pick(a) + pick(y);
  float2x2 f; fill(f, 3); o[8] = sum(f); o[9] = sum(4);
  o[10] = sum3(made(true, a)) + 10 * sum3(made(false, a));
  float2x2 t = a > 1 ? 1 : y; o[11] = sum(t); f = t = 5; o[12] = sum(f) + sum(t);
  F23 q; q = a + 1; q -= 1; q *= 2; o[13] = sum3(q);
  int2x2 k = 7; k += 1; float2x2 w = -a; o[14] = isum(k) + sum(w);
  for (float2x2 i = 0; i[0][0] < 3; i += 1) o[15] = sum(i);
}
"""
MEMBERS = """
struct D { float2x2 m = 3; float k = 1; };
struct Box {
  float2x2 m;
  __init(float v) { m = v; }
  __init(float2x2 a, float2x2 b) { m = a + b; }
  float2x2 get(float2x2 a) { return m + a; }
  float all() { return sum(get(1)); }
  property float2x2 twice { get { return m * 2; } set { m = newValue * 0.5; } }
  static float2x2 unit() { return 1; }
};
interface IGive { float2x2 give(float2x2 a); }
struct One : IGive { float2x2 give(float2x2 a) { return 1; } }
struct Same : IGive { float2x2 give(float2x2 a) { return a; } }
float use<T : IGive>(T g, float v) { return sum(g.give(v)); }
float more(float x, float2x2 m = 2) { return x + sum(m); }
"""
CALLED = """
  o[0] = more(1); o[1] = more(1, a);
  D d = {}; o[2] = sum(d.m);
  Box b = Box(a); o[3] = sum(b.m); Box c = Box(1, a); o[4] = sum(c.m); o[5] = b.all();
  o[6] = sum(b.twice); b.twice = 6; o[7] = sum(b.m); o[8] = sum(Box.unit()); o[9] = sum(b.get(n));
  One g; Same h; o[10] = use(g, 3); o[11] = use(h, 3);
  o[12] = 0; o[13] = 0; o[14] = 0; o[15] = 0;
}
"""
ONCE = """
static int calls = 0;
float next(float v) { calls++; return v + calls; }
struct P { float2x2 m; float2x2 pair[2]; };
"""
CONVERTED = """
  float2x2 m = next(a); o[0] = sum(m); o[1] = sum(next(a)); o[2] = calls;
  P p; p.m = next(1); p.pair[id.x] = 2; p.pair[id.x + 1] = o[17]; o[3] = sum(p.m); o[4] = sum(p.pair[1]) + sum(p.pair[0]);
  float2x2 h = float(a); o[5] = h[0][1] + h[1][0]; o[6] = h[1][1] * 2;
  int2x2 i = int2x2(1, 2, 3, 4); float2x2 f = i; o[7] = sum(f); o[8] = sum(i); f = i * 2; o[9] = sum(f);
  f = 4; o[10] = sum(f); o[11] = sum(f * 2);
  uint2x2 u = 3u; f = u; o[12] = sum(f); bool2x2 b = true; o[13] = b[0][1] && b[1][0] ? 1 : 0;
  o[14] = sum(a > 1 ? i : int2x2(0, 0, 0, 0)); o[15] = sum((a > 3 ? f : 5) * 2);
}
"""
CASES = {
    "stored": (
        DECLARED + MAIN + STORED,
        [30, 45, 45, 189, 315, 94.5, 75, 3002, 45, 60, 2646, 15, 150, 252, 90, 30],
    ),
    "members": (
        MEMBERS + MAIN + CALLED,
        [31, 31, 45, 30, 45, 45, 60, 45, 15, 90, 15, 45, 0, 0, 0, 0],
    ),
    "converted": (
        ONCE + MAIN + CONVERTED,
        [45, 60, 2, 60, 45, 4, 4, 49, 49, 98, 60, 120, 45, 1, 49, 150],
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_values(tmp_path, case, target):
    source, expected = CASES[case]
    buffers = [("f", [0.0] * 16 + [2.0, 1.0])]
    values = kernel_values(
        tmp_path, HEADER + source, target, buffers, 1, suffix=".slang"
    )[0]
    assert values[:16] == expected


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("scalar", ["half", "double"])
def test_the_call_that_gives_the_number_runs_once(tmp_path, scalar, target):
    if target == "rust" or (scalar, target) == ("double", "wgsl"):
        pytest.skip("no matrices of these numbers")
    body = (
        f"{scalar}2x2 m = {scalar}(next(a)); o[0] = float(m[0][1]); o[1] = float(m[1][0]); "
        f"o[2] = calls; m = {scalar}(a); o[3] = float(m[1][0]); float2x2 f = m; o[4] = f[0][1]; }}"
    )
    buffers = [("f", [0.0] * 16 + [2.0, 1.0])]
    values = kernel_values(
        tmp_path, HEADER + ONCE + MAIN + body, target, buffers, 1, suffix=".slang"
    )[0]
    assert values[:5] == [3, 3, 1, 2, 2]
