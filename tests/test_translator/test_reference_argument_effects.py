"""A Metal reference names its argument for the whole call, also when another argument of the call changes it.

``inout`` copies its argument in when its turn comes, so HLSL and GLSL functions saw a value from before the other
arguments were evaluated, and wrote it back over what these had changed.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct S { float x; float y; };
float steps(thread S& a) { a.x++; return 1; }
float after(thread S& a, float v) { return a.x * 10 + v; }
float before(float v, thread S& a) { return a.x * 10 + v; }
float nested(thread S& a) { return after(a, steps(a)); }
float two(thread S& a, thread S& b) { return after(a, steps(b)); }
float quiet(thread S& a, float v) { return 7 + v; }
int bump(thread int& a) { a = a * 3 + 1; return 2; }
int plain(thread int& a, int v) { a += v; return a; }
int wide(thread int (&a)[3], int v) { return a[1] * 10 + v; }
int step3(thread int (&a)[3]) { a[1] += 5; return 3; }
int keep(int v, thread int& a, int w, thread int& b) { b += 1; return v + a * 10 + w * 100 + b * 1000; }
kernel void k(device float* o [[buffer(0)]]) {
  S s; s.x = 1; s.y = 2;
  o[0] = after(s, steps(s));
  o[1] = s.x;
  o[2] = before(steps(s), s);
  o[3] = nested(s);
  o[4] = two(s, s);
  o[5] = after(s, s.x = 9);
  o[6] = quiet(s, steps(s)); o[7] = s.x;
  int n = 1; o[8] = plain(n, bump(n)); o[9] = n;
  int t[3] = {1, 2, 3}; o[10] = wide(t, step3(t));
  int i = 1; o[11] = plain(t[i], bump(t[1])); o[12] = t[1]; o[13] = t[2]; o[14] = i;
  o[15] = keep(n, i, bump(i), n); o[16] = n + i;
  o[17] = plain(t[0], bump(t[0]) + bump(i)); o[18] = t[0]; o[19] = i;
  o[20] = i > 5 ? plain(n, bump(n)) : 4; o[21] = n;
  int all = 0; for (int j = 0; j < 2 && plain(i, bump(i)) > 0; j++) { all += i; } o[22] = all;
}
"""


def _bump(value):
    return value * 3 + 1


def _expected():
    values = [21, 2, 31, 41, 51, 99, 8, 10]  # The structure.
    values += [6, 6, 73, 24, 24, 3, 1]  # A number and the elements of an array.
    n, i = 6 + 1, _bump(1)
    values += [6 + i * 10 + 200 + n * 1000, n + i]
    first, i = _bump(1) + 4, _bump(i)
    values += [first, first, i]
    n = _bump(n) + 2
    values += [n, n]
    total = 0
    for _ in range(2):
        i = _bump(i) + 2
        total += i
    return [*values, total]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_references_see_what_other_arguments_write(tmp_path, target):
    expected = _expected()
    buffers = [("f", [0.0] * len(expected))]
    (values,) = kernel_values(tmp_path, SOURCE, target, buffers, 1)
    assert list(values) == expected
