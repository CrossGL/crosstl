"""CUDA and HIP structures with default member values under the names and in the arrays that a kernel gives them."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_RECORDS = """
struct Pair { int a = 3; int b[2] = {1, 2}; int c; };
struct Other { int a = 5; };
template <int N> struct Tile { int x[N] = {7}; };
"""

_NAMES = _RECORDS + """
__global__ void k(int* o) {
  typedef Pair Local;
  using Again = Local;
  Local p;
  Again q[2];
  { typedef Other Local; Local r; o[1] = r.a + q[1].a; }
  Local s = Local();
  o[0] = p.a + p.b[1];
  o[2] = s.b[1];
  o[3] = sizeof(Again) / sizeof(int);
}
"""

_ARRAYS = _RECORDS + """
__global__ void k(int* o) {
  typedef Tile<4> Local;
  constexpr int n = 2;
  Local t;
  Local grid[2][3];
  Tile<4> row[n + 1];
  o[0] = t.x[0] + t.x[1];
  o[1] = grid[1][2].x[0] + grid[0][1].x[3];
  o[2] = row[2].x[0] + row[1].x[2];
  o[3] = grid[0][0].x[0] * row[0].x[0];
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "source, expected",
    [(_NAMES, [5, 8, 2, 4]), (_ARRAYS, [7, 7, 7, 49])],
    ids=["names", "arrays"],
)
def test_default_members_are_set(tmp_path, source, expected, target, suffix):
    (words,) = kernel_values(
        tmp_path, source, target, [("i", [-1] * 4)], 1, suffix=suffix
    )
    assert list(words) == expected


_SWITCH = """
struct First { int x; };
struct Second { int y; };
__global__ void lookup(int *out) {
    typedef First T;
    int i = int(threadIdx.x);
    switch (i & 3) {
        default:
            typedef Second T;
            T inside;
            inside.y = 5;
            out[i] = inside.y;
            break;
        case 1:
            T next;
            next.y = 7;
            { typedef First T; T nested; nested.x = 8; out[i] = next.y + nested.x; }
            break;
    }
    T after;
    after.x = 3;
    out[i] += after.x;
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_labels_share_an_alias_until_the_end_of_the_switch(tmp_path, suffix, target):
    (out,) = kernel_values(
        tmp_path,
        _SWITCH,
        target,
        [("i", [-77] * 68)],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": (64, 1, 1)},
    )
    assert list(out) == [8, 18, 8, 8] * 16 + [-77] * 4
