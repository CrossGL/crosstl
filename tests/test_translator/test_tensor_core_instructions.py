"""NVIDIA's tensor core instructions in the inline assembly of CUDA programs, against the matrix products in Python."""

import re
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

# D[16][8] = A[16][k] * B[k][8] + C. The rows of A and the columns of B are eight words long.
_PRODUCT = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>
__global__ void k(RESULT* o, const unsigned int* a, const unsigned int* b) {
  __shared__ unsigned int left[16 * 8];
  __shared__ unsigned int right[8 * 8];
  for (int i = threadIdx.x; i < 128; i += 32) left[i] = a[i];
  for (int i = threadIdx.x; i < 64; i += 32) right[i] = b[i];
  __syncthreads();
  const int lane = threadIdx.x;
  // Lanes 8 j to 8 j + 7 pass the rows of matrix j.
  const unsigned int* left_rows = left + (lane % 16) * 8 + (lane / 16) * 4;
  unsigned int x[4]; unsigned int y[2];
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
    : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "l"(left_rows));
  LOAD_RIGHT
  const int row = lane / 4, column = 2 * (lane % 4);
  MULTIPLY
}
"""

_COLUMNS = """
  const unsigned int* right_rows = right + (lane % 8) * 8 + ((lane / 8) * 4) % 8;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
    : "=r"(y[0]), "=r"(y[1]) : "l"(right_rows));
"""

# The rows of B are four words long, and ``.trans`` turns each matrix of eight of them.
_ROWS = """
  const unsigned int* right_rows = right + (lane % 16) * 4;
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
    : "=r"(y[0]), "=r"(y[1]) : "l"(right_rows));
"""

_FOUR = """
  RESULT d[4] = {1, 2, 3, 4};
  asm volatile("mma.sync.aligned.PTX {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
    : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(y[0]), "r"(y[1]));
  o[row * 8 + column] = d[0]; o[row * 8 + column + 1] = d[1];
  o[(row + 8) * 8 + column] = d[2]; o[(row + 8) * 8 + column + 1] = d[3];
"""

_TWO = """
  half2 start[2] = {make_half2(__float2half(1), __float2half(2)), make_half2(__float2half(3), __float2half(4))};
  half2 d[2];
  asm volatile("mma.sync.aligned.PTX {%[d0], %[d1]}, {%2, %3, %4, %5}, {%6, %7}, {%[c0], %[c1]};"
    : [d0] "=r"(d[0]), [d1] "=r"(d[1])
    : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(y[0]), "r"(y[1]), [c0] "r"(start[0]), [c1] "r"(start[1]));
  for (int i = 0; i < 2; ++i) {
    o[(row + 8 * i) * 8 + column] = __half2float(d[i].x);
    o[(row + 8 * i) * 8 + column + 1] = __half2float(d[i].y);
  }
"""

_CASES = {
    "s8": ("m16n8k32.row.col.s32.s8.s8.s32", "int", "b", "b", _COLUMNS, _FOUR),
    "u8": ("m16n8k32.row.col.s32.u8.s8.s32", "int", "B", "b", _COLUMNS, _FOUR),
    "f16": ("m16n8k16.row.col.f32.f16.f16.f32", "float", "e", "e", _COLUMNS, _FOUR),
    "f16-rows": ("m16n8k16.row.col.f32.f16.f16.f32", "float", "e", "e", _ROWS, _FOUR),
    "bf16": ("m16n8k16.row.col.f32.bf16.bf16.f32", "float", "g", "g", _COLUMNS, _FOUR),
    "f16-sum": ("m16n8k16.row.col.f16.f16.f16.f16", "float", "e", "e", _COLUMNS, _TWO),
}


def _packed(kind, rows):
    """The 32-bit words of the matrix ``rows``, whose elements are of the struct format ``kind``, or ``g`` for bfloat16."""
    values = [value for row in rows for value in row]
    if kind == "g":
        data = b"".join(struct.pack("<f", value)[2:] for value in values)
    else:
        data = struct.pack(f"<{len(values)}{kind}", *values)
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def _run_with_a_warp(tmp_path, source, target, buffers):
    """The buffers after one group of 32 threads of the kernel ``source``."""
    path = tmp_path / "kernel.cu"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "vulkan":
        code, count = re.subn(r"(= OpSpecConstant %\w+) 1\b", r"\1 32", code, count=1)
    elif target == "wgsl":
        code, count = re.subn(
            r"(override crossgl_workgroup_size_x: u32);", r"\1 = 32u;", code
        )
    else:
        code, count = "#define CROSSGL_WORKGROUP_SIZE_X 32\n" + code, 1
    assert count == 1
    return run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1, dx_layout=True)


@pytest.mark.parametrize("target", ["vulkan", "directx", "wgsl", "slang"])
@pytest.mark.parametrize("case", _CASES)
def test_a_warp_multiplies_two_matrices(tmp_path, case, target):
    ptx, result, left, right, load, multiply = _CASES[case]
    inner = 32 if left in "bB" else 16
    low = 0 if left == "B" else -9
    a = [[low + (5 * i + 7 * j + i * j) % 19 for j in range(inner)] for i in range(16)]
    b = [[(3 * i + 11 * j + i * j) % 17 - 8 for j in range(8)] for i in range(inner)]
    source = _PRODUCT.replace("LOAD_RIGHT", load).replace("MULTIPLY", multiply)
    source = source.replace("RESULT", result).replace("PTX", ptx)
    rows = b if load is _ROWS else [list(column) for column in zip(*b)]
    kind = "i" if result == "int" else "f"
    buffers = [(kind, [0] * 128), ("I", _packed(left, a)), ("I", _packed(right, rows))]
    values = _run_with_a_warp(tmp_path, source, target, buffers)[0]
    # Registers 0 and 1 of C hold two elements of the rows 0 to 7, registers 2 and 3 of the rows 8 to 15.
    expected = [
        sum(a[i][k] * b[k][j] for k in range(inner)) + 1 + j % 2 + 2 * (i // 8)
        for i in range(16)
        for j in range(8)
    ]
    assert list(values) == expected


@pytest.mark.parametrize("target", ["vulkan", "directx", "wgsl", "slang"])
def test_a_warp_turns_a_matrix_of_halfwords(tmp_path, target):
    source = """
    __global__ void k(unsigned int* o, const unsigned int* a) {
      __shared__ unsigned int rows[8 * 4];
      rows[threadIdx.x] = a[threadIdx.x];
      __syncthreads();
      const unsigned int* address = rows + (threadIdx.x % 8) * 4;
      unsigned int x, y;
      asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 %0, [%1];" : "=r"(x) : "l"(address));
      asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
      o[threadIdx.x] = y;
    }
    """
    matrix = [[100 * i + j for j in range(8)] for i in range(8)]
    buffers = [("I", [0] * 32), ("I", _packed("H", matrix))]
    values = _run_with_a_warp(tmp_path, source, target, buffers)[0]
    assert list(values) == _packed("H", zip(*matrix))


@pytest.mark.parametrize(
    "assembly",
    [
        'asm volatile("lda.global.b32 %0, [%1];" : "=r"(x) : "l"(o));',
        # A product of 64-bit floats, and too few registers.
        'asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 %0, %1, %2, %0;" : "+r"(x) : "r"(x), "r"(x));',
        'asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0}, {%1}, {%2}, {%0};"'
        ' : "+r"(x) : "r"(x), "r"(x));',
    ],
    ids=["load", "doubles", "registers"],
)
def test_other_assembly_is_refused(tmp_path, assembly):
    path = tmp_path / "kernel.cu"
    path.write_text(
        f"__global__ void k(unsigned int* o) {{ unsigned int x = 0; {assembly} o[0] = x; }}"
    )
    with pytest.raises(ValueError, match="no inline assembly"):
        crosstl.translate(str(path), backend="directx")
