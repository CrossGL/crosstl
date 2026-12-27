"""Structures whose pointers the host fills: kernel arguments and ``__constant__`` variables of CUDA and HIP."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HALF = 0x3F000000
PARAMETERS = """
struct Params { float* image; const float* src; int width; float gain; };
__constant__ Params params;
__device__ float fetch(int i) { return params.src[i] * params.gain; }
__global__ void shade() {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < params.width) params.image[i] = fetch(i) + 1.0f;
}
"""
VIEW = """
struct View { const float* src; float* dst; unsigned* hits; int n; float gain; };
__device__ float at(View v, int i) { return i < v.n ? v.src[i] * v.gain : -1.0f; }
__device__ void put(const View& v, int i, float x) { v.dst[i] = x; atomicAdd(v.hits, 1u); }
__global__ void copy(View v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  put(v, i, at(v, i));
}
"""
NESTED = """
struct Grid { float* cells; int w, h; __device__ float& at(int x, int y) { return cells[y * w + x]; } };
struct Sim { Grid prev; Grid next; float k; int* mask; };
__constant__ Sim sim;
__device__ float lap(const Grid& g, int x) { return g.cells[x - 1] + g.cells[x + 1] - 2.0f * g.cells[x]; }
__global__ void advance() {
  Sim s = sim;
  int x = threadIdx.x + 1;
  float* row = s.next.cells + 0 * s.next.w;
  row[x] = s.prev.at(x, 0) + s.k * lap(s.prev, x);
  *(s.mask + x) += 1;
}
"""
MOVED = """
struct Grid { float* cells; int w; };
__global__ void walk(Grid g) {
  float first = *g.cells;
  g.cells += 1;
  g.w += 3;
  g.cells[1] = g.cells[0] + first + g.w;
}
"""
REFUSED = """
struct Node { float value; Node* next; };
struct List { Node* first; };
__global__ void follow(List list, float* out) { *out = list.first->next->value; }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    ("source", "block", "buffers", "expected"),
    (
        (
            PARAMETERS,
            [0, 0, 0, 0, 1, HALF],
            [("f", [9.0]), ("f", [5.0])],
            [[3.5], [5.0]],
        ),
        (
            VIEW,
            [0, 0, 0, 0, 0, 0, 1, HALF],
            [("f", [7.0]), ("f", [0.0]), ("I", [4])],
            [[7.0], [3.5], [5]],
        ),
        (
            NESTED,
            [0, 0, 3, 1, 0, 0, 3, 1, HALF, 0, 0, 0],
            [("f", [1.0, 2.0, 5.0]), ("f", [0.0] * 3), ("i", [7] * 3)],
            [[1.0, 2.0, 5.0], [0.0, 3.0, 0.0], [7, 8, 7]],
        ),
        (MOVED, [0, 0, 1, 0], [("f", [1.0, 2.0, 9.0])], [[1.0, 2.0, 7.0]]),
    ),
    ids=("constants", "argument", "nested", "moved"),
)
def test_each_pointer_is_a_buffer(tmp_path, target, source, block, buffers, expected):
    host, *found = kernel_values(
        tmp_path, source, target, [("I", block), *buffers], 1, suffix=".cu"
    )
    assert host == block
    assert found == expected


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.cu"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_only_written_memory_is_writable(tmp_path):
    code = _translate(tmp_path, VIEW, "wgsl")
    assert "var<storage, read> v_src" in code
    assert "var<storage, read_write> v_dst" in code
    assert "var<storage, read_write> v_hits" in code


def test_the_block_keeps_the_places_of_the_pointers(tmp_path):
    code = _translate(tmp_path, PARAMETERS, "slang")
    assert re.search(
        r"struct Params_host\s*\{\s*uint2 image;\s*uint2 src;\s*int width;\s*float gain;",
        code,
    )
    assert "struct Params\n" not in code


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_cuda_and_hip_keep_the_structure(tmp_path, target):
    code = _translate(tmp_path, VIEW, target)
    assert "v_src" not in code
    assert re.search(r"void copy\([^)]*View v", code)


@pytest.mark.parametrize("target", ("directx", "slang", "vulkan", "wgsl", "rust"))
def test_memory_that_holds_pointers_is_refused(tmp_path, target):
    with pytest.raises(ValueError):
        _translate(tmp_path, REFUSED, target)


@pytest.mark.parametrize("target", ("metal", "vulkan", "directx", "wgsl", "rust"))
def test_kernels_with_arguments_of_one_name_get_buffers_of_their_own(tmp_path, target):
    path = tmp_path / "two.cu"
    path.write_text(
        "template <class T> struct Vec { T* p; int n; };"
        "template <int K> __global__ void scale(Vec<const float> x, Vec<float> y) {"
        "  int i = threadIdx.x; if (i < x.n) y.p[i] = K * x.p[i]; }"
        "template __global__ void scale<2>(Vec<const float>, Vec<float>);"
        "template __global__ void scale<3>(Vec<const float>, Vec<float>);"
        "__global__ void index(float* out) { int x = threadIdx.x; out[x] = x; }"
    )
    output = crosstl.translate(str(path), backend=target)
    assert "ptr<" not in output
    assert "scale_2" in output and "scale_3" in output and "x_p" in output
