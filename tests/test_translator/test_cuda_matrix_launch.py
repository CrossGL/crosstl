"""Tensor instructions use every lane of a CUDA warp."""

import pytest

import crosstl
from crosstl.backend.import_refusals import CudaImportRefused

_SOURCE = """
__global__ void turn(unsigned int* dst, const unsigned int* src) {
    unsigned int x = src[threadIdx.x], y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
        : "=r"(y) : "r"(x));
    dst[threadIdx.x] = y;
}
"""


def _translate(tmp_path, size, source=_SOURCE):
    path = tmp_path / "matrix.cu"
    path.write_text(source)
    options = {} if size is None else {"threadgroup_size": size}
    return crosstl.translate(
        str(path), backend="cgl", source_options=options, format_output=False
    )


@pytest.mark.parametrize("size", [16, [8, 3, 2], [33, 1, 1]])
def test_a_partial_warp_cannot_supply_the_whole_matrix(tmp_path, size):
    with pytest.raises(CudaImportRefused, match="complete 32-thread warps"):
        _translate(tmp_path, size)


@pytest.mark.parametrize("size", [32, [8, 4, 2], None])
def test_full_warps_or_host_launch_keep_the_instruction(tmp_path, size):
    code = _translate(tmp_path, size)
    assert "__shfl_sync" in code
    assert ("@host_workgroup_size" in code) == (size is None)


def test_a_shuffle_alone_does_not_require_a_complete_warp(tmp_path):
    source = """__global__ void k(unsigned int* dst) {
        int tx = threadIdx.x;
        dst[tx] = __shfl_sync(0xffffffffu, tx, 0);
    }"""
    assert "__shfl_sync" in _translate(tmp_path, [8, 3, 2], source)
