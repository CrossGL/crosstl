"""CUDA and HIP pointers that read a local array of structures as an array of other structures of the same elements."""

import pytest

import crosstl
from crosstl.backend.CUDA.reference_parameters import ReferenceParameterError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
template <int N> struct Tile { static constexpr int ne = N; int x[ne] = {0}; };
__device__ void load(Tile<4>& t, const int* p, int step) {
  for (int i = 0; i < 4; ++i) t.x[i] = p[i * step];
}
__global__ void k(int* o, const int* a) {
  typedef Tile<4> Wide;
  Tile<2> tiles[2][4];
  for (int n = 0; n < 2; ++n)
    for (int i = 0; i < 8; i += 4) load(((Wide*) tiles[n])[i / 4], a + 8 * n + i, 1);
  for (int i = 0; i < 4; ++i) {
    o[2 * i] = tiles[i / 2][i % 2 * 2].x[1];
    o[2 * i + 1] = tiles[i / 2][i % 2 * 2 + 1].x[0];
  }
  ((Wide*) tiles[1])[1].x[2] += 5;
  o[8] = ((Wide*) tiles[1])[1].x[2];
  o[9] = tiles[1][3].x[0];
  Tile<2> flat[2];
  if (a[0] == 1) load(((Wide*) flat)[0], a, 2);
  else { load(((Wide*) flat)[0], a, 3); }
  o[10] = flat[1].x[1];
}
"""


def _expected(a):
    tiles = [a[8 * n : 8 * n + 8] for n in range(2)]
    out = []
    for i in range(4):
        row, first = tiles[i // 2], i % 2 * 4
        out += [row[first + 1], row[first + 2]]
    return [*out, tiles[1][6] + 5, tiles[1][6] + 5, a[6] if a[0] == 1 else a[9]]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("first", [1, 2])
def test_views_of_local_records_keep_the_values(tmp_path, first, suffix, target):
    values = [first, *(10 * n + 3 for n in range(1, 16))]
    out = kernel_values(
        tmp_path, SOURCE, target, [("i", [0] * 11), ("i", values)], 1, suffix=suffix
    )[0]
    assert out == _expected(values)


@pytest.mark.parametrize("target", ["metal", "opencl", "cuda", "hip"])
def test_views_of_local_records_reach_the_other_targets(tmp_path, target):
    path = tmp_path / "views.cu"
    path.write_text(SOURCE)
    assert "tiles" in crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "view",
    [
        # The elements are of another type, or the structure holds more than its array.
        "struct Other { float x[4]; };",
        "struct Other { int x[2]; int more; int y; };",
    ],
)
def test_other_views_are_still_refused(tmp_path, view):
    path = tmp_path / "other.cu"
    path.write_text(f"""
        struct Pair {{ int x[2]; }};
        {view}
        __device__ void fill(Other& t) {{ t.x[1] = 3; }}
        __global__ void k(int* o) {{
          Pair pairs[4];
          fill(((Other*) pairs)[o[0]]);
          o[1] = pairs[0].x[1];
        }}
    """)
    with pytest.raises(ReferenceParameterError, match="argument 1 of 'fill'"):
        crosstl.translate(str(path), backend="directx", format_output=False)
