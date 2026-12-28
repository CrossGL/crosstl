"""Structures of CUDA and HIP programs whose pointers a kernel doesn't read."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

CONSTANT = """
struct Params { int first; float* image; float scale; };
__constant__ Params params;
__global__ void k(float* o, const float* q) {
  Params p = params;
  o[blockIdx.x] = q[p.first + blockIdx.x] * params.scale;
}
"""
BUFFER = """
struct Node { int value; Node* next; int weight; };
__global__ void k(int* o, const Node* nodes) {
  Node n = nodes[blockIdx.x];
  o[blockIdx.x] = n.value * nodes[1].weight;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_constant_structure_keeps_the_place_of_a_pointer(tmp_path, suffix, target):
    params = struct.pack("<iiqffff", 1, 0, -1, 2.0, 0, 0, 0)
    buffers = [("B", list(params)), ("f", [0.0] * 2), ("f", [1.0, 2.0, 3.0])]
    _, values, _ = kernel_values(tmp_path, CONSTANT, target, buffers, 2, suffix=suffix)
    assert values == [4.0, 6.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_buffer_keeps_the_place_of_a_pointer(tmp_path, suffix, target):
    nodes = b"".join(struct.pack("<iiqii", v, 0, -1, w, 0) for v, w in ((3, 5), (4, 6)))
    buffers = [("i", [0] * 2), ("B", list(nodes))]
    values, _ = kernel_values(tmp_path, BUFFER, target, buffers, 2, suffix=suffix)
    assert values == [18, 24]


@pytest.mark.parametrize("target", ["metal", "opencl"])
@pytest.mark.parametrize("source", [CONSTANT, BUFFER], ids=["constant", "buffer"])
def test_the_member_is_eight_bytes_elsewhere(tmp_path, source, target):
    path = tmp_path / "kernel.cu"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "uint2 image" in code or "uint2 next" in code


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_pointer_that_is_read_is_a_buffer(tmp_path, target):
    source = CONSTANT.replace("params.scale", "params.image[1]")
    params = struct.pack("<iiqffff", 1, 0, -1, 2.0, 0, 0, 0)
    buffers = [("B", list(params)), ("f", [0.0] * 2), ("f", [1.0, 2.0, 3.0])]
    buffers.append(("f", [5.0, 10.0]))
    _, values, *_ = kernel_values(tmp_path, source, target, buffers, 2, suffix=".cu")
    assert values == [20.0, 30.0]


@pytest.mark.parametrize("target", ["slang", "wgsl", "rust"])
def test_a_pointer_in_a_buffer_that_is_read_is_refused(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(BUFFER.replace("nodes[1].weight", "n.next->weight"))
    with pytest.raises(ValueError):
        crosstl.translate(str(path), backend=target, format_output=False)


def _mixed_pointer_source():
    return CONSTANT.replace("float scale;", "float* gain; float scale;").replace(
        "params.scale", "params.gain[1]"
    )


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_an_unused_pointer_needs_no_descriptor_and_preserves_following_bindings(
    tmp_path, suffix
):
    path = tmp_path / ("kernel" + suffix)
    for source in (CONSTANT, _mixed_pointer_source()):
        path.write_text(source)
        code = crosstl.translate(str(path), backend="directx", format_output=False)
        assert "params_image" not in code
        assert "uint64_t image;" in code
    # The unread first pointer still reserves its original position.
    assert "params_gain : register(t4)" in code


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_live_pointer_keeps_its_slot_after_a_whole_structure_copy(tmp_path, target):
    params = struct.pack("<iiqqff", 1, 0, -1, -1, 2.0, 0)
    buffers = [
        ("B", list(params)),
        ("f", [0.0] * 2),
        ("f", [1.0, 2.0, 3.0]),
        ("f", [5.0, 10.0]),
    ]
    host, values, src, gain = kernel_values(
        tmp_path, _mixed_pointer_source(), target, buffers, 2, suffix=".cu"
    )
    assert host == list(params)
    assert values == [20.0, 30.0]
    assert src == [1.0, 2.0, 3.0]
    assert gain == [5.0, 10.0]
