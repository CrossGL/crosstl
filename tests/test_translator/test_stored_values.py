"""The value of a store into a buffer, ``x = (o[1] = 2.0) * 3.0``, and conditions that store what they test."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

OPERANDS = """
kernel void k(device float* o [[buffer(0)]], device int* n [[buffer(1)]], device float4* q [[buffer(2)]]) {
  o[0] = (o[1] = 2.0f) * 3.0f;
  o[2] = 1.0f + (o[3] = 3.0f);
  o[4] = -(o[5] = 3.0f);
  o[6] = float((n[0] = 7) % 4);
  o[7] = (n[1] = 4) > 3 ? 1.0f : 2.0f;
  o[8] = (q[0] = float4(5.0f, 6.0f, 7.0f, 8.0f)).y;
  o[9] = (q[1] = q[0]).wz.y + 1.0f;
  o[10] = (n[2] = 3.9f) * 2;
}
"""

PLACES = """
static float half_of(float x) { return x * 0.5f; }
static float put(device float* p, float v) { return p[0] = v; }
static float2 pair(float2 a, float2 b) { return a * 10.0f + b; }
kernel void k(device float* o [[buffer(0)]], device int* n [[buffer(1)]], device float4* q [[buffer(2)]]) {
  o[0] = half_of(o[1] = 3.0f);
  float x = o[2] = 4.0f;
  o[3] = x + put(o + 4, 6.0f);
  int k = 1;
  for (int j = 0; j < 3; j++, o[5] = float(j)) k += n[0] = j;
  o[6] = float(k);
  n[1] == 0 ? n[2] = 5 : n[3] = 6;
  switch (n[4] = 2) { case 2: o[7] = 2.0f; break; default: o[7] = 9.0f; }
  o[8] = o[9] = o[10] = 3.0f;
  float2 l;
  l = pair(l = float2(1.0f, 2.0f), (q[0] = float4(4.0f)).xy);
  o[11] = l.y;
}
"""

CONDITIONS = """
kernel void k(device float* o [[buffer(0)]], device int* n [[buffer(1)]], device float4* q [[buffer(2)]]) {
  int x = 1, y = 2;
  if (x = 8) o[0] = float(x);
  if ((y = 0)) o[1] = 1.0f; else o[1] = float(y) + 5.0f;
  o[2] = (x = 3) ? float(x) : 0.5f;
  if ((n[1] = 8) && (n[2] = 0)) o[3] = 1.0f;
  for (int i = 0; (n[3] = 0); i++) o[4] = 1.0f;
  do { o[5] += 1.0f; } while ((n[4] = 0));
  if (!(n[5] = 5)) o[6] = 1.0f;
  n[6] = 4;
  while ((n[6] = n[6] - 1) > 0) o[7] += 1.0f;
}
"""

FLOATS = [0.0] * 12
EXPECTED = {
    "operands": (
        OPERANDS,
        [6.0, 2.0, 4.0, 3.0, -3.0, 3.0, 3.0, 1.0, 6.0, 8.0, 6.0, 0.0],
        [7, 4, 3, 7, 7, 7, 7],
    ),
    "places": (
        PLACES,
        [1.5, 3.0, 4.0, 10.0, 6.0, 3.0, 4.0, 2.0, 3.0, 3.0, 3.0, 24.0],
        [2, 7, 7, 6, 2, 7, 7],
    ),
    "conditions": (
        CONDITIONS,
        [8.0, 5.0, 3.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0],
        [7, 8, 0, 0, 0, 5, 0],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", EXPECTED)
def test_a_store_has_the_value_that_it_stores(tmp_path, case, target):
    source, floats, numbers = EXPECTED[case]
    values = kernel_values(
        tmp_path,
        HEADER + source,
        target,
        [("f", FLOATS), ("i", [7] * 7), ("f", [0.0] * 8)],
        1,
    )
    assert values[0] == floats
    assert values[1] == numbers


BYTES = """
kernel void k(device float* o [[buffer(0)]], device uchar* c [[buffer(1)]], device char* d [[buffer(2)]],
              constant int& n [[buffer(3)]]) {
  o[0] = float((c[0] = 300) + 1);
  c[1] = c[2] = n;
  o[1] = float(c[3] = n) + float(d[0] = n);
  o[2] = float(c[4] += n);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_the_value_of_a_stored_byte_drops_the_other_bits(tmp_path, target):
    values = kernel_values(
        tmp_path,
        HEADER + BYTES,
        target,
        [("f", [0.0] * 3), ("I", [0] * 8), ("i", [0] * 4), ("i", [456])],
        1,
    )
    assert values[0] == [45.0, 200.0 - 56.0, 200.0]


def test_a_store_as_an_operand_is_enclosed(tmp_path):
    source = "o[0] = (o[1] = 2.0f) * 3.0f; o[2] = 1.0f;"
    path = tmp_path / "kernel.metal"
    path.write_text(
        f"{HEADER}kernel void k(device float* o [[buffer(0)]]) {{ {source} }}"
    )
    for target in ("directx", "opengl", "cuda", "opencl", "rust"):
        code = crosstl.translate(str(path), backend=target, format_output=False)
        assert "o[1] = 2.0 * 3.0" not in code, target
        assert "buffer_store" not in code, target


CROSSGL = """
shader Stores {
    compute {
        @ numthreads(1, 1, 1)
        void main(RWStructuredBuffer<float> o @buffer(0), RWStructuredBuffer<int> n @buffer(1)) {
            buffer_store(o, 0, buffer_store(o, 1, 2.0) * 3.0);
            if (n[0] = 8) { buffer_store(o, 2, float(n[0])); }
        }
    }
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_crossgl_stores_have_values_too(tmp_path, target):
    values = kernel_values(
        tmp_path,
        CROSSGL,
        target,
        [("f", [0.0] * 3), ("i", [1])],
        1,
        suffix=".cgl",
    )
    assert values == [[6.0, 2.0, 8.0], [8]]
