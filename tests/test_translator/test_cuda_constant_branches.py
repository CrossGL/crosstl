"""Compile-time choices and constants of CUDA and HIP functions: ``if constexpr``, ``static_assert`` and ``__func__``."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SUFFIXES = (".cu", ".hip")

# The branch that would stop the program belongs to no instance.
CHOSEN_BRANCHES = """
__device__ int stop(const char* name) { printf("%s", name); __trap(); return 1; }
template <int I_, int J_> struct Tile {
  static constexpr int I = I_;
  static constexpr int J = J_;
  static __device__ int index(int lane) {
    if constexpr (I == 16 && J == 8) { return lane * 2; }
    else if constexpr (I == 32) { return lane; }
    else { stop(__FUNCTION__); return -1; }
  }
};
__global__ void k(int* o, const int* a) {
  o[0] = Tile<16, 8>::index(a[0]) + 100 * Tile<32, 8>::index(a[1]);
}
"""

# ``n`` and ``last`` have another value in each block.
CONSTANTS_OF_ONE_NAME = """
template <int n, bool last> __device__ int step(int x) { return last ? x * n : x + n; }
__global__ void k(int* o, const int* a) {
  int m = a[0];
  o[0] = a[1]; o[1] = a[2];
  for (int i = 0; i < m; ++i) {
    constexpr bool last = false;
    constexpr int n = 2;
    o[0] = step<n, last>(o[0]);
  }
  if (m > 3) {
    constexpr int n = 3;
    constexpr bool last = false;
    o[0] = step<n, last>(o[0]);
    return;
  }
  constexpr bool last = true;
  constexpr int n = 5;
  o[1] = step<n, last>(o[1]);
}
"""

CONSTANT_FUNCTIONS = """
static constexpr __device__ int lanes() { return 32; }
static constexpr __device__ int warps() { return 256 / lanes(); }
template <int N> struct Tile { static constexpr int I = N; int x[N]; };
template <int n> __device__ int pick(int a) {
  constexpr int count = warps();
  const int factor = 3;
  static_assert(count * Tile<n>::I == 64, "size");
  constexpr int rows = 16 / Tile<n>::I;
  int table[rows][count];
  for (int i = 0; i < count; i++) table[a & 1][i] = i * factor;
  return table[a & 1][a & 7];
}
__global__ void k(int* o, const int* a) { o[0] = pick<8>(a[0]); o[1] = pick<8>(a[1]); }
"""

NAMES = """
struct Tile {
  static __device__ int where(int x) { printf("%s", __func__); return x; }
};
template <int n> __device__ int twice(int x) { printf("%s", __FUNCTION__); return n * x; }
__global__ void k(int* o) {
  auto more = [&](int x) { printf("%s", __func__); return x; };
  o[0] = Tile::where(o[1]) + twice<2>(o[2]) + more(o[3]);
  printf("%s", __func__);
}
"""


def _first_values(tmp_path, source, target, suffix, given):
    buffers = [("i", [0, 0]), ("i", given)]
    return kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)[0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_only_the_chosen_branches_of_a_member_function_stay(tmp_path, suffix, target):
    out = _first_values(tmp_path, CHOSEN_BRANCHES, target, suffix, [7, 9])
    assert out[0] == 14 + 900


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("count, expected", [(2, [14, 55]), (4, [21, 11])])
def test_constants_of_one_name_keep_their_own_values(
    tmp_path, count, expected, suffix, target
):
    given = [count, 10, 11]
    out = _first_values(tmp_path, CONSTANTS_OF_ONE_NAME, target, suffix, given)
    assert out == expected


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_constant_functions_give_assertions_and_sizes(tmp_path, suffix, target):
    out = _first_values(tmp_path, CONSTANT_FUNCTIONS, target, suffix, [5, 14])
    assert out == [15, 18]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_function_knows_its_name(tmp_path, target, suffix):
    path = tmp_path / f"names{suffix}"
    path.write_text(NAMES)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    for name in ("where", "twice", "operator()", "k"):
        assert code.count(f'printf("%s", "{name}")') == 1
