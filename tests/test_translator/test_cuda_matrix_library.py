"""CUDA's matrix library (``mma.h``) gives the matrix product, whichever way the operands lie in memory."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
#include <mma.h>
USING
__global__ void k(R* o, const T* a, const T* b) {
  SCOPE::fragment<SCOPE::matrix_a, SHAPE, T, SCOPE::LAYOUT_A> fa;
  SCOPE::fragment<SCOPE::matrix_b, SHAPE, T, SCOPE::LAYOUT_B> fb;
  SCOPE::fragment<SCOPE::accumulator, SHAPE, R> fc;
  SCOPE::load_matrix_sync(fa, a, 32);
  SCOPE::load_matrix_sync(fb, b, 32);
  SCOPE::fill_fragment(fc, (R) 0);
  SCOPE::mma_sync(fc, fa, fb, fc);
  for (int i = 0; i < fc.num_elements; ++i) fc.x[i] = fc.x[i] * (R) 2;
  SCOPE::store_matrix_sync(o, fc, 32, SCOPE::mem_row_major);
}
"""
WIDE = ("vulkan", "opengl", "wgsl")
A = [(7 * i * i + 3 * i) % 19 - 9 for i in range(1024)]
B = [(5 * i * i + 11 * i) % 17 - 8 for i in range(1024)]


def _source(element, shape, layouts, using="", scope="nvcuda::wmma"):
    first, second = layouts
    names = {
        "USING": using,
        "SCOPE::": f"{scope}::" if scope else "",
        "SHAPE": ", ".join(map(str, shape)),
        "LAYOUT_A": f"{first}_major",
        "LAYOUT_B": f"{second}_major",
        "R": "float" if element == "half" else "int",
        "(T": f"({element}",
        " T": f" {element}",
    }
    source = SOURCE
    for name, text in names.items():
        source = source.replace(name, text)
    return source


def _product(shape, layouts):
    rows, columns, inner = shape

    def at(values, layout, row, column):
        return values[row * 32 + column if layout == "row" else column * 32 + row]

    out = [0] * 1024
    for row in range(rows):
        for column in range(columns):
            out[row * 32 + column] = 2 * sum(
                at(A, layouts[0], row, k) * at(B, layouts[1], k, column)
                for k in range(inner)
            )
    return out


def _run(tmp_path, source, target, element):
    if element == "half":
        result, operand = "f", "f" if target in WIDE else "e"
    else:
        result, operand = "i", "i" if target in (*WIDE, "directx") else "b"
    buffers = [(result, [0] * 1024), (operand, A), (operand, B)]
    size = {"threadgroup_size": [32, 1, 1]}
    return kernel_values(
        tmp_path, source, target, buffers, 1, suffix=".cu", source_options=size
    )[0]


@pytest.mark.parametrize("shape", [(16, 16, 16), (32, 8, 16), (8, 32, 16)])
@pytest.mark.parametrize("element", ["half", "int8_t"])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_product_of_two_tiles(tmp_path, target, element, shape):
    layouts = ("row", "col") if shape[0] != 8 else ("col", "row")
    source = _source(element, shape, layouts)
    assert _run(tmp_path, source, target, element) == _product(shape, layouts)


@pytest.mark.parametrize(
    "using, scope",
    [
        ("using namespace nvcuda;", "wmma"),
        ("using namespace nvcuda::wmma;", ""),
        ("namespace wmma = nvcuda::wmma;", "wmma"),
        ("namespace tile = nvcuda::wmma;", "tile"),
    ],
)
def test_the_library_goes_by_other_names(tmp_path, using, scope):
    source = _source("half", (16, 16, 16), ("row", "col"), using, scope)
    out = _run(tmp_path, source, "vulkan", "half")
    assert out == _product((16, 16, 16), ("row", "col"))


@pytest.mark.parametrize("target", ["metal", "opencl", "cuda", "hip", "mojo"])
def test_the_other_targets_get_the_library(tmp_path, target):
    path = tmp_path / "k.cu"
    path.write_text(_source("half", (16, 16, 16), ("row", "col")))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "nvcuda" not in code


def test_a_program_without_the_library_does_not_get_it(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text("__global__ void k(float* o) { o[0] = 1.0f; }")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    assert "matrix" not in code
