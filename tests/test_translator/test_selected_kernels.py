"""One kernel of a file that holds others, which must not decide about its translation.

See :mod:`crosstl.translator.semantics.selected_entry`.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

CUDA = """
struct block { float scale; unsigned char codes[4]; };
// Nothing here says what ``bytes`` points into, so no target can write ``unknown`` and ``other``.
__device__ int unknown(const void* bytes, int i) { return *((const short*) bytes + i); }
__device__ float unit(float value) { return value * 0.5f; }
__global__ void other(int* o, const block* b, const float* x) {
    const void* at = blockIdx.x > 1 ? (const void*) b : (const void*) x;
    o[blockIdx.x] = unknown(at, 1);
}
__global__ void scale(float* o, const void* b) {
    const block* blocks = (const block*) b;
    o[blockIdx.x] = unit(blocks[0].scale * blocks[0].codes[blockIdx.x]);
}
"""
OPENCL = """
kernel void other(global float* o) { o[0] = missing(o[1]); }
kernel void scale(global float* o, global const float* x) { size_t i = get_global_id(0); o[i] = 2 * x[i]; }
"""


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_the_other_kernels_are_not_translated(tmp_path, target):
    path = tmp_path / "blocks.cu"
    path.write_text(CUDA)
    with pytest.raises(ValueError):
        crosstl.translate(str(path), backend=target, entry_point="other")
    code = crosstl.translate(str(path), backend=target, entry_point="scale")
    assert "unit(" in code and "unknown" not in code and "other" not in code
    # A block with the scale 2.0 and the codes 1 to 4.
    buffers = [("f", [0.0] * 4), ("I", [0x40000000, 0x04030201])]
    values = kernel_values(
        tmp_path, CUDA, target, buffers, 4, suffix=".cu", entry_point="scale"
    )
    assert values[0] == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_an_opencl_file(tmp_path, target):
    path = tmp_path / "kernels.cl"
    path.write_text(OPENCL)
    code = crosstl.translate(str(path), backend=target, entry_point="scale")
    assert "missing" not in code


def test_an_unknown_name_keeps_its_error(tmp_path):
    path = tmp_path / "kernels.cl"
    path.write_text(OPENCL.replace("missing", "sqrt"))
    with pytest.raises(ValueError, match="entry point 'none' was not found"):
        crosstl.translate(str(path), backend="opengl", entry_point="none")
