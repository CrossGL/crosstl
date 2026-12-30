"""The block of an HLSL ``case`` is a scope of its own, and the selector may be the number 0."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BLOCKS = """
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)] void main() {
  float held = 3.0f;
  switch ((int)o[0]) {
    case 1: { float held = 5.0f; o[1] = held; break; }
    case 4: { held = held + 1.0f; break; }
    default: { float held = 7.0f; o[1] = held; break; }
  }
  o[2] = held;
  switch (0) { case 0: o[3] = 2.0f; break; default: o[3] = 1.0f; break; }
}
"""

# The labels of the outer switch stand in the block of its first case.
NESTED_LABELS = """
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)] void main() {
  switch ((int)o[0]) {
    case 1: { float held = 5.0f; o[1] = held; o[2] = 1.0f; break; case 2: o[2] = 2.0f; break; }
    default: o[2] = 3.0f; break;
  }
}
"""


def _run(tmp_path, source, target, selector):
    values = [("f", [selector, 0, 0, 0])]
    (found,) = kernel_values(
        tmp_path, source, target, values, 1, suffix=".hlsl", dx_layout=True
    )
    return found[1:]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_case_does_not_see_the_variable_of_another(tmp_path, target):
    found = {n: _run(tmp_path, BLOCKS, target, n) for n in (1, 4, 0)}
    assert found == {1: [5, 3, 2], 4: [0, 4, 2], 0: [7, 3, 2]}


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_labels_in_the_block_of_a_case(tmp_path, target):
    found = {n: _run(tmp_path, NESTED_LABELS, target, n) for n in (1, 2, 3)}
    assert found == {1: [5, 1, 0], 2: [0, 2, 0], 3: [0, 3, 0]}
