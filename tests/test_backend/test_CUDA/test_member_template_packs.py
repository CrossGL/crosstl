"""Member templates that take any number of arguments, as the accessor of an array view does."""

import pytest

from tests.kernel_value_helpers import kernel_values

SOURCE = """
template <int N> struct Shape {
    int dim[N];
    __device__ int operator[](int i) const { return dim[i]; }
};
template <typename T, int N> struct View {
    T* data;
    Shape<N> shape;
    template <typename... I> __device__ T& at(I... index) const {
        int place[] = {index...};
        int offset = 0;
        for (int i = 0; i < N; ++i) offset = offset * shape[i] + place[i];
        return data[offset];
    }
};
__global__ void k(const float* in, float* out) {
    Shape<2> two = {{2, 3}};
    Shape<3> three = {{1, 2, 3}};
    View<const float, 2> a{in, two};
    View<const float, 3> b{in, three};
    View<float, 2> o{out, two};
    o.at(1, 2) = a.at(1, 1) * 10.0f + b.at(0, 1, 2);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "wgsl", "opengl"])
def test_each_call_has_its_own_number_of_arguments(tmp_path, target):
    values = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [0, 1, 2, 3, 4, 5]), ("f", [0] * 6)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert list(values[1]) == [0, 0, 0, 0, 0, 45]


def test_a_function_returns_the_element_it_computes(tmp_path):
    source = """
    __device__ int& cell(int* grid, int x, int y) {
        int row = y;
        if (row > 1) row = 1;
        return grid[row * 3 + x];
    }
    __global__ void k(int* grid) { cell(grid, 2, 7) = 9; cell(grid, 0, 0) += 4; }
    """
    values = kernel_values(
        tmp_path,
        source,
        "vulkan",
        [("i", [1, 2, 3, 4, 5, 6])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert list(values[0]) == [5, 2, 3, 4, 5, 9]
