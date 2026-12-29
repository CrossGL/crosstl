"""CUDA and HIP overloads with fixed arguments in otherwise dependent record types."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TILES = """
template<int R, int C, typename T, int Layout=0> struct Tile { T n; };
template<int C, typename T> static __device__ int extent(const Tile<16, C, T>& t) { return C+t.n; }
template<int C, typename T> static __device__ int extent(const Tile<32, C, T>& t) { return 32*C+t.n; }
template<int C, typename T> static __device__ int extent(const Tile<16, C, T, 1>& t) { return 16*C+t.n; }
__global__ void eval(int* out) {
    using Input = Tile<16, 4, int>;
    Input a[2];
    a[0].n=3; a[1].n=5;
    Tile<32, 4, int> b;
    b.n=7;
    Tile<16, 4, int, 1> c;
    c.n=2;
    out[0] = extent(a[0]);
    out[1] = extent(a[1]);
    out[2] = extent(b);
    out[3] = extent(c);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_fixed_dimensions_and_default_layout_distinguish_overloads(tmp_path, suffix):
    path = tmp_path / f"tiles{suffix}"
    path.write_text(TILES)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "generic<" not in code and "extent(" not in code
    assert code.count("i32 extent_") == 3


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_the_chosen_overloads_run_on_each_tile(tmp_path, suffix, target):
    values = kernel_values(tmp_path, TILES, target, [("i", [0] * 4)], 1, suffix=suffix)
    assert list(values[0]) == [7, 9, 135, 66]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_constant_in_the_overload_is_looked_up_at_its_declaration(tmp_path, suffix):
    source = """
constexpr int ROWS = 16;
template<int R, typename T> struct Tile { T n; };
template<typename T> static __device__ int extent(const Tile<ROWS, T>& t) { return 16 + t.n; }
template<typename T> static __device__ int extent(const Tile<32, T>& t) { return 32 + t.n; }
__global__ void eval(int* out){
    constexpr int ROWS = 32;
    Tile<16, int> a;
    Tile<ROWS, int> b;
    a.n=3; b.n=1;
    out[0] = extent(a);
    out[1] = extent(b);
}
    """
    path = tmp_path / f"scope{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert code.count("(Tile_16_int t)") == code.count("(Tile_32_int t)") == 1
    result = kernel_values(
        tmp_path, source, "vulkan", [("i", [0] * 2)], 1, suffix=suffix
    )
    assert list(result[0]) == [19, 33]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_shared_template_arguments_must_agree_when_selecting_an_overload(
    tmp_path, suffix
):
    source = """
    template<int R, int C> struct Grid { int n; };
    template<int N> static __device__ int size(const Grid<N, N>& t) { return N + t.n; }
    template<int N> static __device__ int size(const Grid<N, 7>& t) { return 7 + t.n; }
    __global__ void eval(int* out) {
        Grid<2, 2> a; a.n = 1;
        Grid<2, 7> b; b.n = 2;
        out[0] = size(a);
        out[1] = size(b);
    }
    """
    values = kernel_values(
        tmp_path, source, "vulkan", [("i", [0] * 2)], 1, suffix=suffix
    )
    assert list(values[0]) == [3, 9]
