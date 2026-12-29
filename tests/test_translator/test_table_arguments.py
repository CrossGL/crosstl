"""Functions that take tables of different lengths as pointers get a copy for each length."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = """
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
%s
}
"""

SERIES = """
template <typename T> T series(T x, const float table[], const int count) {
  T sum = 0;
  for (int i = 0; i < count; ++i) { sum = sum * x + table[i]; }
  return sum;
}
"""

# Both tables have one name, as in PyTorch's ``i1``: the second one is declared after the block of the first.
SAME_NAME = HEAD + SERIES + """
inline float both(float x) {
  if (x <= 2) {
    constexpr float table[] = {1, 2, 3};
    return series(x, table, 3);
  }
  constexpr float table[] = {4, 5};
  return series(x, table, 2);
}
""" + KERNEL % "for (int i = 0; i < 3; i++) { d[i] = both(s[i]); }"

# A function that reads the low bits of an address makes SPIR-V output follow all pointers of the file.
WITH_ADDRESSES = SAME_NAME.replace(
    "kernel void",
    """
void copy_bytes(device uchar* to, const device uchar* from, uint n) {
  const uint low = ((size_t)to | (size_t)from) & 3;
  uint i = 0;
  if (low == 0) { for (; i + 4 <= n; i += 4) { *(device uint*)(to + i) = *(const device uint*)(from + i); } }
  for (; i < n; ++i) { to[i] = from[i]; }
}
kernel void""",
)

# ``outer`` hands its table on. One call passes a member, and one a variable that is not constant.
HANDED_ON = (
    HEAD
    + SERIES
    + """
struct Tables { float first[2]; int count; };
float outer(float x, const thread float* values, int n) { return series(x, values, n) + values[0]; }
"""
    + KERNEL % """
  Tables tables = {{s[0], s[1]}, 2};
  float own[4] = {s[0], s[1], s[2], 1};
  d[0] = outer(2, tables.first, tables.count);
  d[1] = outer(2, own, 4);
  const float fixed[3] = {1, 0, 2};
  d[2] = series(3.0f, fixed, 3);
"""
)

WRITTEN = (
    HEAD
    + """
void shift(thread float* values, int n, float by) { for (int i = 0; i < n; i++) { values[i] += by; } }
void twice(thread float* values, int n) { shift(values, n, 1); values[n - 1] *= 2; }
"""
    + KERNEL % """
  float a[2] = {s[0], s[1]}; float b[3] = {s[0], s[1], s[2]};
  twice(a, 2); twice(b, 3); shift(b, 2, 10);
  d[0] = a[0]; d[1] = a[1]; d[2] = b[0]; d[3] = b[1]; d[4] = b[2];
"""
)

# A function that writes a table calls one that only reads it, and which a constant is passed to as well.
SHARED_READER = (
    HEAD
    + SERIES
    + """
float fill(thread float* values, int n, float by) {
  for (int i = 0; i < n; i++) { values[i] = by + i; }
  return series(2.0f, values, n);
}
"""
    + KERNEL % """
  constexpr float table[] = {1, 2, 3}; float own[2] = {0, 0};
  d[0] = fill(own, 2, s[0]); d[1] = own[1]; d[2] = series(2.0f, table, 3);
"""
)

STRUCTURES = (
    HEAD
    + """
struct Step { float scale; int by; };
float walk(float x, const thread Step* steps, int n) {
  for (int i = 0; i < n; i++) { x = x * steps[i].scale + steps[i].by; } return x;
}
"""
    + KERNEL % """
  constexpr Step first[] = {{2, 1}, {3, 0}}; const Step second[3] = {{1, 1}, {2, 2}, {1, 4}};
  d[0] = walk(s[0], first, 2); d[1] = walk(s[0], second, 3);
"""
)

# The pointer moves, or starts inside a table.
MOVING = (
    HEAD
    + """
float walk(const thread float* p, int n) { float s = 0; while (n-- > 0) { s = s * 2 + *p++; } return s; }
"""
    + KERNEL % """
  constexpr float fixed[] = {1, 0, 2, 5}; float own[] = {s[0], s[1], s[2]};
  d[0] = walk(fixed + 1, 3); d[1] = walk(&own[int(s[0])], 2); d[2] = walk(fixed, 4);
"""
)

ONE_TABLE = (
    HEAD
    + SERIES
    + KERNEL % "constexpr float table[] = {1, 2, 3}; d[0] = series(s[0], table, 3);"
)

SOURCES = {
    "same-name": (SAME_NAME, [1, 2, 3], [6, 11, 17]),
    "with-addresses": (WITH_ADDRESSES, [1, 2, 3], [6, 11, 17]),
    "handed-on": (
        HANDED_ON,
        [3, 4, 5],
        [3 * 2 + 4 + 3, 3 * 8 + 4 * 4 + 5 * 2 + 1 + 3, 11],
    ),
    "written": (WRITTEN, [1, 2, 3], [2, 6, 12, 13, 8]),
    "shared-reader": (SHARED_READER, [3], [10, 4, 11]),
    "structures": (STRUCTURES, [2], [15, 12]),
    "moving": (MOVING, [1, 2, 3], [9, 7, 17]),
    "one-table": (ONE_TABLE, [2], [11]),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", SOURCES)
def test_values(tmp_path, name, target):
    source, values, expected = SOURCES[name]
    buffers = [("f", [float(v) for v in values]), ("f", [0.0] * len(expected))]
    _read, written = kernel_values(tmp_path, source, target, buffers, 1)
    assert [*written] == expected
