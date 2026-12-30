"""Slang's enumerations without a name declare constants of the module or of the structure around them."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
enum { COUNT = 5, STEP = 2 };
enum : uint { LOW = 3u, NEXT, LAST = COUNT * 2, END };
RWStructuredBuffer<float> o : register(u0);
struct Holder { enum { SIZE = 3 }; int v; int get() { return v * int(SIZE); } };
float half_of(float v) { return v / 2; }
[shader("compute")] [numthreads(1, 1, 1)]
void k() {
  Holder h; h.v = 2;
  float a[COUNT];
  for (int i = 0; i < COUNT; i++) a[i] = i * int(STEP);
  for (int n = 0; n < 3; n++) a[n] += 1;
  o[0] = a[COUNT - 1] + a[2] + h.get() + half_of(3);
  o[1] = int(Holder::SIZE) + int(LOW) * 10 + int(NEXT) * 100 + int(END) * 1000;
  switch (int(o[2])) { case STEP: o[2] = int(COUNT); break; default: o[2] = 7; }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_enumerators_of_an_unnamed_enumeration(tmp_path, target):
    values = [("f", [0, 0, 2])]
    ((*found,),) = kernel_values(tmp_path, SOURCE, target, values, 1, suffix=".slang")
    assert found == [20.5, 11433, 5]
