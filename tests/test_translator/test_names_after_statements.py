"""A name that a block, a branch, a loop or a ``switch`` hides means the outer declaration again behind it."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BODY = """
  float all = 0;
  for (int COUNT = 0; COUNT < 4; COUNT++) all += COUNT;
  { float fast = 0.5f; all += fast * COUNT; }
  { int GRID = 3; while (GRID < 5) { GRID++; all += GRID; } }
  { unsigned STEP = 9; for (unsigned i = 0; i < STEP; i += 3) all += 10; if (STEP == 9) all += 100; }
  switch (int(o[1])) { case STEP: { int slow = 1; all += slow; break; } default: break; }
  o[0] = all + half_of(6) + GRID[1] + slow;
  float v = 5;
  for (int v = 0; v < 2; v++) o[1] = v;
  if (o[1] > 0) { int v = 3; o[1] += v / 2; } else { int v = 4; o[1] = v; }
  o[1] += v / 2;
  { bool COUNT = o[1] > 1; o[2] = COUNT ? 1 : 2; }
}
"""

ENUMS = "enum { COUNT = 5, STEP = 2 };\nenum Mode : int { fast = 7, slow = 9 };\n"

SOURCES = {
    ".metal": "#include <metal_stdlib>\nusing namespace metal;\n" + ENUMS + """
constant int GRID[2] = {4, 6};
float half_of(float COUNT) { return COUNT / STEP; }
kernel void k(device float* o [[buffer(0)]]) {""" + BODY.replace("unsigned", "uint"),
    ".cl": (
        ENUMS.replace(" : int", "")
        + """
__constant int GRID[2] = {4, 6};
float half_of(float COUNT) { return COUNT / STEP; }
__kernel void k(__global float* o) {"""
        + BODY.replace("unsigned", "uint").replace("int(o[1])", "(int)o[1]")
    ),
}


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_an_outer_name_is_read_behind_a_statement(tmp_path, target, suffix):
    values = [("f", [0, 2, 0])]
    source = SOURCES[suffix]
    ((*found,),) = kernel_values(tmp_path, source, target, values, 1, suffix=suffix)
    assert found == [6 + 2.5 + 9 + 30 + 100 + 1 + 3 + 6 + 9, 4.5, 1]
