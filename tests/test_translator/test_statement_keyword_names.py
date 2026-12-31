"""``match``, ``let`` and ``loop``: words that start a statement in CrossGL and are plain names in other languages."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

VARIABLES = """#include <metal_stdlib>
using namespace metal;
kernel void main0(device float* out [[buffer(0)]], constant uint& let [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  float loop = out[i];
  { float match = loop; match += 1.0f; match = match * 2.0f; match++; out[i] = match; }
  { float let = out[i]; let *= 2.0f; ++let; let--; let -= 0.5f; out[i + 1] = let; }
  float3 match = float3(loop);
  match.y = 4.0f;
  match[2] = 7;
  if (match.x > 3.0f) match.x = 1.0f; else match = float3(2.0f);
  out[i + 2] = match.x + match.y + match.z;
  uint first = let & 1u ? let : 1u;
  { uint match = first; out[i + 3] = (match << 1) + (match ^ 1u) + (match >= 2u && match <= 9u ? match : 0u); }
}
"""
FUNCTIONS = """#include <metal_stdlib>
using namespace metal;
void let(thread float& x, float y) { x += y; }
float match(thread float& x, float y) { x *= y; return x; }
kernel void main0(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float value = out[i];
  let(value, 2.0f);
  match(value, (1.0f + 1.0f) * 2.0f);
  out[i + 1] = value + match(value, 0.5f);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_variables(tmp_path, target):
    buffers = [("f", [3, 0, 0, 0]), ("I", [5])]
    values = kernel_values(tmp_path, VARIABLES, target, buffers, 1)
    assert values[0] == [9, 17.5, 6, 10 + 4 + 5]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_functions(tmp_path, target):
    values = kernel_values(tmp_path, FUNCTIONS, target, [("f", [3, 0])], 1)
    assert values[0] == [3, 30]


def test_statements():
    program = parse("""
shader S {
    compute {
        void main() {
            let first = 1;
            match (first) { 1 => { first = 2; } _ => { first = 3; } }
            match first { 1 => { first = 2; } _ => { first = 3; } }
            loop { break; }
        }
    }
}
""")
    (stage,) = program.stages.values()
    kinds = [type(node) for node in stage.entry_point.body.statements]
    assert kinds == [A.VariableNode, A.MatchNode, A.MatchNode, A.LoopNode]
