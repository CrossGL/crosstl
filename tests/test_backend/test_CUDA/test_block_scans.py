"""CUDA CUB scans cover a whole block, including prefixes across warp boundaries."""

import pytest

import crosstl
from crosstl.backend.import_refusals import CudaImportRefused
from crosstl.translator.semantics.static_assertions import StaticAssertionFailedError
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <cub/cub.cuh>
__global__ void prefix(int* dst, const int* src) {
    using Scan = cub::BlockScan<int32_t, 64>;
    __shared__ typename Scan::TempStorage storage;
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int value = src[i];
    int offset;
    Scan(storage).ExclusiveSum(value, offset);
    dst[i] = offset;
}
"""


def _translate(tmp_path, source, size=None, target="cgl"):
    path = tmp_path / "prefix.cu"
    path.write_text(source)
    options = {} if size is None else {"threadgroup_size": size}
    return crosstl.translate(
        str(path), target, format_output=False, source_options=options
    )


def test_cuda_host_still_selects_the_block_size(tmp_path):
    result = _translate(tmp_path, SOURCE)
    assert "@host_workgroup_size" in result
    assert "offset = workgroupExclusiveAdd(value);" in result
    assert "TempStorage" not in result
    assert "cub::BlockScan" not in result


@pytest.mark.parametrize("target", ("vulkan", "directx", "opengl", "wgsl"))
@pytest.mark.parametrize("inclusive", (False, True))
def test_whole_block_scan_across_two_warps(tmp_path, target, inclusive):
    source = SOURCE
    if inclusive:
        source = (
            source.replace("int offset;", "")
            .replace("ExclusiveSum(value, offset)", "InclusiveSum(value, value)")
            .replace("dst[i] = offset", "dst[i] = value")
        )
    inputs = [(index * 5) % 17 - 6 for index in range(128)]
    expected = []
    for index, value in enumerate(inputs):
        if index % 64 == 0:
            total = 0
        expected.append(total + value if inclusive else total)
        total += value
    guard = [-555] * 4
    outputs, unchanged = kernel_values(
        tmp_path,
        source,
        target,
        [("i", [-1] * 128 + guard), ("i", inputs + guard)],
        2,
        suffix=".cu",
        source_options={"threadgroup_size": (64, 1, 1)},
    )
    assert list(outputs) == expected + guard
    assert list(unchanged) == inputs + guard


@pytest.mark.parametrize("size", ((32, 1, 1), (32, 2, 1), (64, 1, 2)))
def test_cuda_block_dimensions_must_match(tmp_path, size):
    with pytest.raises(CudaImportRefused, match="requires a block"):
        _translate(tmp_path, SOURCE, size)


@pytest.mark.parametrize(
    ("before", "after"),
    (
        ("__shared__ typename", "typename"),
        ("storage;", "storage[2];"),
        ("int value", "float value"),
        ("int offset;", "__shared__ int offset;"),
        ("int offset;", "int offset; if (threadIdx.x & 1) return;"),
        ("int offset;", "int offset[2];"),
        ("value, offset", "value, offset, i"),
        ("int32_t, 64", "int32_t, 64, cub::BLOCK_SCAN_RAKING"),
        ("dst[i] = offset;", "dst[i] = offset + sizeof(storage);"),
        ("int offset;", "int offset; int workgroupExclusiveAdd;"),
    ),
)
def test_unsupported_overloads_and_storage_stay_refused(tmp_path, before, after):
    with pytest.raises(CudaImportRefused, match="cub::BlockScan"):
        _translate(tmp_path, SOURCE.replace(before, after))


def test_a_sibling_kernel_can_use_its_own_block_size(tmp_path):
    source = SOURCE + """
__global__ void copy(int *dst, const int *src) {
    dst[threadIdx.x] = src[threadIdx.x];
}
"""
    path = tmp_path / "kernels.cu"
    path.write_text(source)
    options = {"threadgroup_size": (32, 1, 1)}
    shader = crosstl.translate(
        str(path), "vulkan", entry_point="copy", source_options=options
    )
    assert "LocalSize 32 1 1" in shader
    assert "OpControlBarrier" not in shader
    for entry in ("prefix", None):
        with pytest.raises(StaticAssertionFailedError, match="requires a block"):
            crosstl.translate(
                str(path), "vulkan", entry_point=entry, source_options=options
            )


def test_a_workgroup_uniform_return_before_the_scan_is_safe(tmp_path):
    source = (
        SOURCE.replace("__global__ void prefix", "__device__ void scan_block").replace(
            "int offset;", "if (blockIdx.x % 2) return; int offset;"
        )
        + """
__global__ void prefix(int *dst, const int *src) {
    scan_block(dst, src);
}
"""
    )
    assert "OpControlBarrier" in _translate(tmp_path, source, (64, 1, 1), "vulkan")
    for broken in (
        source.replace("blockIdx.x % 2", "threadIdx.x % 2"),
        source.replace(
            "scan_block(dst, src)", "if (threadIdx.x == 0) scan_block(dst, src)"
        ),
        source.replace(
            "scan_block(dst, src)", "if (threadIdx.x == 0) return; scan_block(dst, src)"
        ),
    ):
        with pytest.raises(CudaImportRefused, match="every thread"):
            _translate(tmp_path, broken, (64, 1, 1), "vulkan")


def test_cuda_type_name_cannot_be_rebound(tmp_path):
    source = SOURCE.replace("using Scan", "using int32_t = short; using Scan")
    with pytest.raises(CudaImportRefused, match="hide a CUDA type"):
        _translate(tmp_path, source)


def test_an_unsigned_scan_keeps_wraparound(tmp_path):
    source = SOURCE.replace("int32_t", "uint32_t").replace("int ", "unsigned int ")
    inputs = [0xFFFFFFFC, 9] * 32
    expected = []
    value = 0
    for item in inputs:
        expected.append(value)
        value = (value + item) & 0xFFFFFFFF
    outputs, unchanged = kernel_values(
        tmp_path,
        source,
        "vulkan",
        [("I", [0] * 64), ("I", inputs)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": (64, 1, 1)},
    )
    assert list(outputs) == expected
    assert list(unchanged) == inputs


def test_a_const_input_and_the_direct_cub_header(tmp_path):
    source = SOURCE.replace("int value", "const int value").replace(
        "<cub/cub.cuh>", "<cub/block/block_scan.cuh>"
    )
    assert "offset = workgroupExclusiveAdd(value);" in _translate(tmp_path, source)


def test_only_the_sdk_block_scan_has_the_builtin_semantics(tmp_path):
    other = SOURCE.replace("<cub/cub.cuh>", "<stdint.h>")
    assert "workgroupExclusiveAdd" not in _translate(tmp_path, other)
