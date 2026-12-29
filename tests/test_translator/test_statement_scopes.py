"""A name that a statement declares hides the one outside it until the statement ends."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

STATEMENTS = {
    "for (int v = 0; v < 3; v++) w += float(v);": (3, 0),
    "for (int k = 0; k < 3; k++) { float v = w; w += v; }": (0, 8),
    "if (v > 0) { float v = w; w += v; } else { float v = 9; w -= v; }": (0, 2),
    "while (w < 9) { float v = w; w += v; }": (0, 16),
    "do { float v = w; w += v; v = -100; } while (v * 0 + w < 9);": (0, 16),
    "switch (int(w)) { case 1: { float v = w; w += v; break; } default: w = 5; }": (
        0,
        2,
    ),
    "switch (int(w)) { case 1: float v = w; w += v; }": (0, 2),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_outer_name_returns_after_a_statement(tmp_path, target):
    functions = "\n".join(
        f"float2 f{index}(float v) {{ float w = 1; {statement} v *= 2; return float2(v, w); }}"
        for index, statement in enumerate(STATEMENTS)
    )
    calls = "\n".join(
        f"  o[{index} * 2] = f{index}(x).x; o[{index} * 2 + 1] = f{index}(x).y;"
        for index in range(len(STATEMENTS))
    )
    count = 2 * len(STATEMENTS)
    source = f"""#include <metal_stdlib>
using namespace metal;
{functions}
[[kernel, max_total_threads_per_threadgroup(1)]]
void k(device float* o [[buffer(0)]]) {{
  float x = o[0];
{calls}
  float a[3] = {{5, 6, 7}};
  const int c = 8;
  float3 d = 9;
  for (int a = 0; a < 2; a++) o[{count}] += a;
  for (int c = 0; c < 2; c++) o[{count}] += c;
  for (int d = 0; d < 2; d++) o[{count}] += d;
  o[{count}] += a[2] + 10 * c + 100 * d.z;
}}
"""
    options = {"source_options": {"threadgroup_size": (1, 1, 1)}}
    (out,) = kernel_values(
        tmp_path, source, target, [("f", [3] + [0] * count)], 1, **options
    )
    expected = []
    for added, total in STATEMENTS.values():
        expected += [6, 1 + added if added else total]
    assert out == [*expected, 3 + 7 + 80 + 900]
