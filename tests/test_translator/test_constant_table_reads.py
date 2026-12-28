"""Arrays in the ``__constant__`` memory of CUDA and HIP, read element by element at the bytes the host wrote."""

import re
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

DECLARED = """
#include <cuda_fp16.h>
enum Kind { Matte, Mirror = 5, Glass };
enum class Level : unsigned char { Low, High = 9 };
struct Small { unsigned char a; short b; bool c; };
struct Wide { float3 normal; float bias; int2 cell; float scale; };
struct Row { float weights[3]; Kind kind; };
"""
# The type, how the host packs one element, the element of number ``n``, how a kernel reads it and what it reads.
ELEMENTS = {
    "float": ("f", lambda n: [n + 0.5], "{}", lambda n: n + 0.5),
    "int": ("i", lambda n: [n - 3], "{}", lambda n: n - 3),
    "unsigned char": ("B", lambda n: [200 + n], "{}", lambda n: 200 + n),
    "signed char": ("b", lambda n: [n - 100], "{}", lambda n: n - 100),
    "short": ("h", lambda n: [n - 3000], "{}", lambda n: n - 3000),
    "bool": ("?", lambda n: [n % 3 == 1], "{}", lambda n: n % 3 == 1),
    "float2": ("2f", lambda n: [n, -n], "{}.y", lambda n: -n),
    "float3": ("3f", lambda n: [n, 2 * n, 3 * n], "{}.z", lambda n: 3 * n),
    "uchar4": ("4B", lambda n: [n, n + 1, n + 2, n + 3], "{}.w", lambda n: n + 3),
    "Kind": ("i", lambda n: [[0, 5, 6][n % 3]], "{} == Glass", lambda n: n % 3 == 2),
    "Level": ("B", lambda n: [9 * (n & 1)], "{} == Level::High", lambda n: n & 1),
    "Small": ("Bxh?x", lambda n: [n, 7 * n, n & 1], "{}.b", lambda n: 7 * n),
    "Wide": ("4f2if4x", lambda n: [n] * 4 + [n, -n, 0.25 * n], "{}.scale", None),
    "Row": ("3fi", lambda n: [n, n + 0.25, n, 5], "{}.weights[1]", None),
}
READS = {"Wide": lambda n: 0.25 * n, "Row": lambda n: n + 0.25}


def _source(kind, suffix):
    read = ELEMENTS[kind][2]
    kernel = f"""
__constant__ {kind} before;
__constant__ {kind} table[24];
__constant__ {kind} grid[2][3][4];
__global__ void k(float* o) {{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  o[2 * i] = (float)({read.format("table[(5 * i) % 24]")});
  o[2 * i + 1] = (float)({read.format("grid[i & 1][i % 3][i & 3]")});
}}
"""
    declared = DECLARED
    if suffix == ".hip":
        declared = declared.replace("cuda_fp16.h", "hip/hip_runtime.h")
    return declared + kernel


def _bytes(kind, count):
    form, written = ELEMENTS[kind][:2]
    data = b"".join(struct.pack("<" + form, *written(n)) for n in range(count))
    return data + bytes(-len(data) % 16)


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("kind", ELEMENTS)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_element_is_read_from_the_bytes_of_the_host(tmp_path, target, kind, suffix):
    buffers = [("B", list(_bytes(kind, count))) for count in (1, 24, 24)]
    result = kernel_values(
        tmp_path,
        _source(kind, suffix),
        target,
        [*buffers, ("f", [0.0] * 48)],
        24,
        suffix,
    )
    value = ELEMENTS[kind][3] or READS[kind]
    expected = []
    for i in range(24):
        expected.append(float(value((5 * i) % 24)))
        expected.append(float(value(12 * (i & 1) + 4 * (i % 3) + (i & 3))))
    assert result[-1] == expected


TABLE = """
__constant__ float table[4096];
__global__ void k(float* o) { int i = threadIdx.x; o[i] = table[i & 4095]; }
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("target", ("directx", "opengl", "gles", "slang", "vulkan"))
def test_a_kernel_reads_one_element_and_not_the_whole_table(tmp_path, target, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(TABLE)
    output = crosstl.translate(str(path), backend=target, format_output=False)
    assert "for (" not in output and "OpLoopMerge" not in output
    # The block holds words, which are spaced as any uniform buffer allows.
    if target == "vulkan":
        assert re.search(r"OpDecorate %\d+ ArrayStride 16", output)
        assert "GL_EXT_scalar_block_layout" not in output
    else:
        assert "4096" not in output and "[1024]" in output


NARROW = """
struct Pixels { uchar4 row[4]; };
__constant__ unsigned char bytes[8];
__constant__ short rows[4][8];
__constant__ uchar4 colors[8];
__constant__ Pixels pixels;
__device__ int pick(const uchar4* row, int i) { return row[i].y; }
__device__ int first(const short* row, int i) { return row[i]; }
__global__ void k(float* o) {
  int i = threadIdx.x;
  const uchar4* p = pixels.row + 1;
  const uchar4* q = &colors[2];
  o[i] = bytes[i] + rows[i & 3][i] + first(rows[i & 3], i) + p[i].y + pick(colors, i) + pick(q, i);
}
"""


@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_metal_keeps_the_width_of_the_elements(tmp_path, suffix):
    path = tmp_path / f"k{suffix}"
    path.write_text(NARROW)
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    for member in (
        "uchar elements[8];",
        "short elements[4][8];",
        "uchar4 elements[8];",
    ):
        assert member in output
    assert "bytes_block.bytes.elements[i]" in output
    # MSL takes the address of an element in memory, not of the converted copy of one.
    assert "&uint4(" not in output
    assert "&pixels_block.pixels.row[0] + 1" in output
    assert "&colors_block.colors.elements[2]" in output


def test_a_local_variable_may_have_the_name_of_a_table(tmp_path):
    path = tmp_path / "k.cu"
    path.write_text(
        "__constant__ short t[8]; __device__ int f(int t) { return t + 1; }"
        "__global__ void k(int* o) { int i = threadIdx.x; o[i] = f(t[i]); }"
    )
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert ".elements[i]" in output and "return t + 1;" in output


def test_a_table_is_read_directly_through_crossgl(tmp_path):
    source, kernel = tmp_path / "k.cu", tmp_path / "k.cgl"
    source.write_text(TABLE)
    kernel.write_text(crosstl.translate(str(source), backend="cgl"))
    output = crosstl.translate(str(kernel), backend="directx", format_output=False)
    assert "for (" not in output and "uint4 table[1024]" in output
