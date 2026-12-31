"""Functions that look for something in memory and return a pointer to it, for targets without pointers."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Node { float key; float next; };
device float* find(device float* a, int n, float v) {
  for (int j = 0; j < n; ++j) { if (a[j] == v) return a + j; }
  return a;
}
const device float* skip(const device float* a, float v) { while (*a != v) ++a; return a; }
template <typename T> thread T* last(thread T* a, T v, int n) {
  thread T* found = a;
  for (thread T* p = a; p != a + n; p++) { if (*p == v) found = p; }
  return found;
}
device float* second(device float* a, int n, float v) {
  device float* after = find(a, n, v) + 1;
  return find(after, n - 1, v);
}
device Node* follow(device Node* nodes, float key) {
  int at = 0;
  while (nodes[at].key != key) { at = int(nodes[at].next); }
  return &nodes[at];
}
constant float* pick(constant float* t, bool up) { int k = 0; if (up) { k = 2; } return up ? t + k : &t[1]; }
constant float table[4] = {10.0f, 20.0f, 30.0f, 40.0f};
kernel void go(device float* o [[buffer(0)]], device float* w [[buffer(1)]], device Node* nodes [[buffer(2)]],
               const device int* index [[buffer(3)]]) {
  device float* f = find(w, 4, 3.0f);
  o[0] = f[1];
  *f = 9.0f;
  o[1] = *skip(w + index[1], 4.0f);
  float t[5] = {1, 2, 5, 2, 7};
  *last(t, 2.0f, 5) = 8.0f;
  o[2] = t[1] * 10.0f + t[3];
  o[3] = second(w, 6, 5.0f)[1];
  follow(nodes, 3.0f)->key = 33.0f;
  o[4] = pick(table, w[0] > 0.0f)[1] + *pick(table, w[0] > 5.0f);
}
"""

TWO_BUFFERS = """#include <metal_stdlib>
using namespace metal;
device float* either(device float* a, device float* b, int n) {
  for (int j = 0; j < n; ++j) { if (a[j] > 0.0f) return a + j; }
  return b;
}
kernel void go(device float* o [[buffer(0)]], device float* w [[buffer(1)]]) { o[0] = *either(o, w, 4); }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target):
    buffers = [
        ("f", [0.0] * 5),
        ("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 8.0, 0.0, 0.0]),
        ("f", [1.0, 2.0, 2.0, 0.0, 3.0, 1.0]),
        ("i", [0, 2]),
    ]
    written, memory, nodes, _index = kernel_values(tmp_path, SOURCE, target, buffers, 1)

    assert written == [4.0, 4.0, 28.0, 8.0, 60.0]
    assert memory == [1.0, 2.0, 9.0, 4.0, 5.0, 6.0, 5.0, 8.0, 0.0, 0.0]
    assert nodes == [1.0, 2.0, 2.0, 0.0, 33.0, 1.0]


def test_targets_with_pointers_return_them(tmp_path):
    path = tmp_path / "go.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert "device float* find(device float* a, int n, float v)" in code
    assert "return a + j;" in code


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("found", [2, None])
def test_pointers_into_one_of_two_buffers(tmp_path, target, found):
    first = [0.0, 0.0, 7.0, 8.0] if found else [0.0] * 4
    buffers = [("f", first), ("f", [5.0, 6.0])]
    written = kernel_values(tmp_path, TWO_BUFFERS, target, buffers, 1)

    assert list(written[0]) == [7.0 if found else 5.0, *first[1:]]
