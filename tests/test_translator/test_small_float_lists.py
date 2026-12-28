"""Lists and constants of ``bfloat`` values.

HLSL output holds a ``bfloat`` as the low 16 bits of a ``uint``. The elements of a list were converted as if they were
unsigned integers, so 1.5 became 1.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [target for target in VALUE_TARGETS if target != "rust"]

LISTS = """
#include <metal_stdlib>
using namespace metal;
struct P { bfloat v; bfloat w[2]; };
struct Q { P p[2]; bfloat3 u; };
constant bfloat K[2] = {bfloat(1.5f), bfloat(2.5f)};
P make(bfloat a, bfloat b) { return {a, {b, a}}; }
float total(array<bfloat, 2> m) { return float(m[0]) + 10.0f * float(m[1]); }
kernel void run(device const float* a [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  bfloat x = bfloat(a[0]), y = bfloat(a[1]);
  bfloat d[2][2] = {{x, y}, {y, x}};
  bfloat3 e[2] = {bfloat3(x, y, x), bfloat3(y, x, y)};
  threadgroup bfloat t[2];
  t[0] = x; t[1] = y;
  P p = {y, {y, x}};
  P r = make(x, y);
  Q q = {{{x, {x, y}}, {y, {y, x}}}, bfloat3(x, x, y)};
  array<bfloat, 2> m = {x, y};
  bfloat s[3] = {};
  o[0] = float(d[0][1]) + 10.0f * float(d[1][1]);
  o[1] = float(e[0].y) + 10.0f * float(e[1].y);
  o[2] = float(p.w[1]) + 10.0f * float(p.v);
  o[3] = float(r.w[0]) + 10.0f * float(r.w[1]);
  o[4] = float(q.p[1].w[0]) + 10.0f * float(q.p[0].w[0]) + 100.0f * float(q.u.z);
  o[5] = total(m);
  o[6] = float(K[0]) + 10.0f * float(K[1]) + float(s[2]);
  o[7] = float(t[1]);
  m = {y, x};
  o[8] = total(m);
  o[9] = total({y, y});
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_lists_of_bfloat_keep_their_values(tmp_path, target):
    buffers = [("f", [0.5, 3.0]), ("f", [0.0] * 10)]
    values = kernel_values(tmp_path, LISTS, target, buffers, 1)
    assert values[1] == [8.0, 8.0, 30.5, 8.0, 308.0, 30.5, 26.5, 3.0, 8.0, 33.0]


CONSTANTS = """
#include <metal_stdlib>
using namespace metal;
constant T K[2] = {T(1.5f), T(2.5f)};
constant T L[2][2] = {{T(1.5f), T(2.5f)}, {T(3.5f), T(0.1f)}};
constant T3 M[2] = {T3(1.0f, 2.0f, 3.0f), T3(T(4.5f))};
constant T3 N = T3(1.0f, 2.0f, 0.5f);
constant T S = T(0.25f);
kernel void run(device const float* a [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  o[0] = float(K[i]) + 10.0f * float(K[i + 1]); o[1] = float(L[i + 1][i]) + 10.0f * float(L[i][1]) ;
  o[2] = float(M[i].y) + 10.0f * float(M[i + 1].z); o[3] = float(N.z) + float(S); o[4] = float(L[1][1]); }
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("element", ["bfloat", "half", "float"])
def test_constant_arrays_of_small_floats(tmp_path, target, element):
    source = CONSTANTS.replace("T3", f"{element}3").replace("T(", f"{element}(")
    source = source.replace("constant T ", f"constant {element} ")
    buffers = [("f", [0.0]), ("f", [0.0] * 5)]
    values = kernel_values(tmp_path, source, target, buffers, 1)
    # 0.1 rounds to 0.10009765625 in bfloat16 and to 0.0999755859375 in half.
    assert values[1] == pytest.approx([26.5, 28.5, 47.0, 0.75, 0.1], rel=2**-8)
