"""Kernels of one file that take different buffers of one name, read through shared helper functions."""

import pytest

import crosstl

# ``nodes`` is the second buffer of the first kernel and the first of the other, so they are two resources. The
# vectors of its elements are read and written through generated functions that name the resource.
SOURCE = """
struct Node { float3 low; float3 high; int left; };
__global__ void build(const unsigned* codes, Node* nodes, int n) {
    int i = threadIdx.x;
    nodes[i].left = codes[i] + n;
    nodes[i].low = make_float3(codes[i], 1.0f, 2.0f);
}
__global__ void grow(Node* nodes, float* out, int n) {
    int i = threadIdx.x;
    float3 low = nodes[i].low;
    nodes[i].high = make_float3(low.x + n, low.y, low.z);
    out[i] = nodes[i].high.x + nodes[i].high.z;
}
"""


@pytest.mark.parametrize("target", ["vulkan", "metal", "directx", "wgsl", "slang"])
def test_program_translates(tmp_path, target):
    path = tmp_path / "bvh.cu"
    path.write_text(SOURCE)
    assert crosstl.translate(str(path), backend=target)
