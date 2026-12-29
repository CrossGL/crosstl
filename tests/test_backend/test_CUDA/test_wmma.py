"""CUDA warp matrix operations on whole half and bfloat16 fragments."""

import struct

import pytest

import crosstl
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.CudaParser import CudaParser
from crosstl.backend.import_refusals import CudaImportRefused
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda::wmma;
constexpr int K = 16;
__global__ void eval(const half* A, const half* B, float* C) {
    int warp = threadIdx.x / 32;
    fragment<matrix_a, 16, 16, K, half, row_major> a;
    fragment<matrix_b, 16, 16, K, half, col_major> b;
    fragment<accumulator, 16, 16, K, float> c;
    fill_fragment(c, 1.0f);
    for (int pass = 0; pass < 2; pass++) {
        load_matrix_sync(a, A + warp * 512 + pass * 256, K);
        load_matrix_sync(b, B + pass * 256, K);
        mma_sync(c, a, b, c);
    }
    store_matrix_sync(C + warp * 256, c, 16, mem_row_major);
}
"""


def _cgl(tmp_path, source=SOURCE, size=None):
    path = tmp_path / "warp.cu"
    path.write_text(source)
    options = {} if size is None else {"threadgroup_size": size}
    return crosstl.translate(
        str(path), backend="cgl", source_options=options, format_output=False
    )


def _qualified(prefix, using):
    source = SOURCE.replace("using namespace nvcuda::wmma;", using)
    for name in (
        "fragment<",
        "matrix_a,",
        "matrix_b,",
        "accumulator,",
        "row_major>",
        "col_major>",
        "mem_row_major)",
        "load_matrix_sync(",
        "fill_fragment(",
        "mma_sync(",
        "store_matrix_sync(",
    ):
        source = source.replace(name, prefix + name)
    return source


@pytest.mark.parametrize(
    "source",
    [
        SOURCE,
        _qualified("nvcuda::wmma::", ""),
        _qualified("w::", "namespace w = nvcuda::wmma;"),
    ],
)
def test_declares_the_warp_width_without_fixing_the_launch_size(tmp_path, source):
    code = _cgl(tmp_path, source)
    assert "@host_workgroup_size" in code
    assert "@workgroup_size(" not in code
    assert code.count("32, unspecified, cuda_wmma>") == 3
    assert "cooperative_matrix_fill(1.0f)" in code
    assert "cooperative_matrix_load(b," in code
    assert ", K, 0, true);" in code
    assert "cooperative_matrix_multiply_accumulate(c, a, b, c);" in code
    assert "cooperative_matrix_store(" in code
    assert "mma_sync" not in code


@pytest.mark.parametrize("m,n", [(8, 32), (32, 8)])
def test_rectangular_tiles_keep_the_product_shape_and_memory_order(tmp_path, m, n):
    source = SOURCE.replace("16, 16, K", f"{m}, {n}, K")
    source = source.replace("row_major> a", "col_major> a")
    source = source.replace("col_major> b", "row_major> b")
    source = source.replace("mem_row_major", "mem_col_major")
    source = source.replace(
        "A + warp * 512 + pass * 256, K", f"A + warp * {32*m} + pass * {16*m}, {m}"
    )
    source = source.replace("B + pass * 256, K", f"B + pass * {16*n}, {n}")
    source = source.replace("c, 16, mem_col_major", f"c, {m}, mem_col_major")
    code = _cgl(tmp_path, source, size=[64, 1, 1])
    assert f"CooperativeMatrix<f16, {m}, 16, subgroup, matrix_a," in code
    assert f"CooperativeMatrix<f16, 16, {n}, subgroup, matrix_b," in code
    assert f"CooperativeMatrix<f32, {m}, {n}, subgroup, accumulator," in code
    assert code.count(", 0, true);") == 2
    assert "@workgroup_size(64, 1, 1)" in code


def test_using_directive_is_scoped_and_ordered():
    source = """
    #include <mma.h>
    __global__ void before() { fragment<int, 1> a; }
    namespace inner {
        using namespace nvcuda::wmma;
        __global__ void group() { fragment<accumulator, 16, 16, 16, float> b; }
    }
    __global__ void after() { fragment<int, 1> c; }
    """
    kernels = CudaParser(CudaLexer(source).tokenize()).parse().kernels
    assert [k.body[0].vtype for k in kernels] == [
        "fragment<int, 1>",
        "nvcuda::wmma::fragment<accumulator, 16, 16, 16, float>",
        "fragment<int, 1>",
    ]


def test_explicit_partial_warps_are_not_treated_as_whole(tmp_path):
    with pytest.raises(CudaImportRefused, match="complete 32-thread warps"):
        _cgl(tmp_path, size=[16, 3, 1])


@pytest.mark.parametrize(
    "before,after",
    [
        ("mma_sync(c, a, b, c)", "mma_sync(c, a, b, c, true)"),
        ("mma_sync(c, a, b, c)", "mma_sync(c, b, a, c)"),
        ("matrix_a, 16, 16", "matrix_a, 8, 32"),
        ("K = 16", "K = 8"),
        ("K, float>", "K, half>"),
        ("row_major> a", "unknown_order> a"),
        ("mem_row_major);", "unknown_order);"),
        ("    store_matrix_sync", "    c.x[0] = 1.0f; store_matrix_sync"),
        ("    store_matrix_sync", "    consume(c); store_matrix_sync"),
        ("    store_matrix_sync", "    consume(&c); store_matrix_sync"),
        ("    store_matrix_sync", "    int mem_row_major = 1; store_matrix_sync"),
        ("    int warp", "    int K = 16; int warp"),
        ("    int warp", "    int cooperative_matrix_fill = 0; int warp"),
        ("    int warp", "    int mma_sync = 0; int warp"),
        ("    int warp", "    int c = 1; int warp"),
        ("float> c;", "float> c[1];"),
    ],
)
def test_opaque_partial_or_unsupported_uses_are_refused(tmp_path, before, after):
    assert before in SOURCE
    with pytest.raises(CudaImportRefused, match="CUDA WMMA"):
        _cgl(tmp_path, SOURCE.replace(before, after))


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "wgsl", "slang"])
def test_two_independent_warps_accumulate_two_tiles_each(tmp_path, target, bf16):
    source = SOURCE
    if bf16:
        source = source.replace("cuda_fp16", "cuda_bf16").replace("half", "nv_bfloat16")
    a = [float(i * 3 % 7 - 2) / 2 for i in range(1024)]
    b = [float(i * 5 % 11 - 3) / 4 for i in range(512)]
    expected = [
        1.0
        + sum(
            a[512 * warp + 256 * tile + 16 * i + k] * b[256 * tile + 16 * j + k]
            for tile in range(2)
            for k in range(16)
        )
        for warp in range(2)
        for i in range(16)
        for j in range(16)
    ]
    kind = "e" if target in {"directx", "slang"} else "f"
    if bf16 and target in {"directx", "slang", "vulkan"}:
        kind = "H"

        def bits(x):
            return int.from_bytes(struct.pack("<f", x), "little") >> 16

        a, b = list(map(bits, a)), list(map(bits, b))
    guards = [-16384.0, 65504.0]
    left, right, output = kernel_values(
        tmp_path,
        source,
        target,
        [(kind, a), (kind, b), ("f", [0.0] * 512 + guards)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [64, 1, 1]},
    )
    assert left == a and right == b
    assert output == expected + guards
