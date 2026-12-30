"""Labels of a ``switch`` that read named constants, of the program or of the function."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

METAL = "#include <metal_stdlib>\nusing namespace metal;\n"

LOCAL = """
constant int SIZE = 5;
float kind(int v) {
  const int LAST = SIZE - 1;
  const uint NEXT = 7u;
  constexpr int WIDTH = 9;
  switch (v) {
    case LAST: return 10;
    case 2: return 20;
    case int(NEXT): return 40;
    case WIDTH + 1: return 50;
    case -LAST: return 60;
    default: return 30;
  }
}
float third(uint v) {
  const uint A = 1, B = A + 1;
  { const uint A = 6; switch (v) { case A: return 3; case B: return 4; default: break; } }
  switch (v) { case A: return 5; default: return 6; }
}
kernel void k(device float* o [[buffer(0)]]) {
  int n = int(o[0]);
  o[1] = kind(n) + 100 * kind(n - 2) + 10000 * kind(n + 3);
  o[2] = kind(n + 6) + 100 * kind(-n) + 10000 * kind(n + 5);
  o[3] = third(n + 2) + 10 * third(n - 2) + 100 * third(n - 3) + 1000 * third(n);
}
"""

GLOBAL = """
constant int KIND = 2;
constant int LAST = KIND + 3;
constant uint NEXT = 7;
kernel void k(device float* o [[buffer(0)]]) {
  for (int i = 0; i < 5; i++) {
    switch (int(o[i])) {
      case KIND: o[i] = 10; break;
      case LAST: o[i] = 20; break;
      case NEXT: o[i] = 30; break;
      case KIND + 2: o[i] = 40; break;
      default: o[i] = 50;
    }
  }
}
"""


HIDDEN = """
constant int KIND = 2;
kernel void k(device float* o [[buffer(0)]]) {
  switch (int(o[0])) {
    case KIND: o[1] = 1; break;
    default: { const int KIND = 8; o[1] = KIND; }
  }
  const int KIND = 9;
  switch (int(o[0]) + 7) { case KIND: o[2] = 3; break; case 2: o[2] = 4; break; default: o[2] = 5; }
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_labels_read_the_constant_in_scope(tmp_path, target):
    values = [("f", [2, 0, 0])]
    (found,) = kernel_values(tmp_path, METAL + HIDDEN, target, values, 1)
    assert found == [2, 1, 3]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_labels_read_constants_of_the_function(tmp_path, target):
    values = [("f", [4, 0, 0, 0])]
    (found,) = kernel_values(tmp_path, METAL + LOCAL, target, values, 1)
    assert found == [4, 402010, 306050, 6543]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_labels_read_constants_of_the_program(tmp_path, target):
    values = [("f", [2, 5, 7, 4, 3])]
    (found,) = kernel_values(tmp_path, METAL + GLOBAL, target, values, 1)
    assert found == [10, 20, 30, 40, 50]


# ``{C}`` declares a constant of the function.
FUNCTION = """
  {C} int w = LAST - 1; int n = int(o[0]);
  {C} int q = w * 2;
  float v[w], z[q + 1];
  for (int i = 0; i < q + 1; i++) { z[i] = i; if (i < w) v[i] = i + 0.5f; }
  o[3] = z[q] + v[w - 1];
  {C} uint u = 1u;
  switch (n) {
    case u: o[1] = 5.0f; break;
    case w + 4: o[1] = 6.0f; break;
    case q: o[1] = 7.0f; break;
    default: o[1] = 8.0f;
  }
  { {C} int inner = w; switch (n) { case inner: o[2] = 1.0f; break; default: o[2] = 2.0f; } }
}
"""

HEADERS = {
    ".metal": (
        METAL + "enum { LAST = 4 };\nkernel void k(device float* o [[buffer(0)]]) {"
    ),
    ".cu": "enum { LAST = 4 };\n__global__ void k(float* o) {",
    ".hip": "enum { LAST = 4 };\n__global__ void k(float* o) {",
    ".hlsl": (
        """static const int LAST = 4;
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)] void k() {"""
    ),
    ".slang": (
        """static const int LAST = 4;
RWStructuredBuffer<float> o : register(u0);
[shader("compute")] [numthreads(1, 1, 1)] void k() {"""
    ),
    ".comp": (
        """#version 450
const int LAST = 4;
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { float o[]; };
void main() {"""
    ),
}


@pytest.mark.parametrize("suffix", HEADERS)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_constants_of_a_function_are_labels_and_lengths(tmp_path, target, suffix):
    source = HEADERS[suffix] + FUNCTION
    source = source.replace("{C}", "static const" if suffix == ".slang" else "const")
    options = {"suffix": suffix}
    if suffix in {".cu", ".hip"}:
        source = source.replace("uint", "unsigned")
        options["source_options"] = {"threadgroup_size": [1, 1, 1]}
    if suffix == ".comp":
        source = source.replace("case u:", "case int(u):")
    if suffix == ".hlsl":
        options["dx_layout"] = True
    found = [
        kernel_values(tmp_path, source, target, [("f", [n, 0, 0, 0])], 1, **options)[0]
        for n in (1, 7, 6, 3)
    ]
    assert found == [[1, 5, 2, 8.5], [7, 6, 2, 8.5], [6, 7, 2, 8.5], [3, 8, 1, 8.5]]
