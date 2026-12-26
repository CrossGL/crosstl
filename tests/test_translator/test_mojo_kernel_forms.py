"""Ways in which a Mojo program marks its kernels and the buffers they write."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

LAUNCHES = {
    "checked": "ctx.enqueue_function_checked[scale, scale](1, grid_dim=4, block_dim=1)",
    "signature": "ctx.enqueue_function[scale, scale](1, grid_dim=4, block_dim=1)",
    "compiled": (
        "var kernel = ctx.compile_function[scale, scale]()\n"
        "        ctx.enqueue_function(kernel, 1, grid_dim=4, block_dim=1)"
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("launch", LAUNCHES)
def test_launches_that_check_the_arguments_name_a_kernel(tmp_path, launch, target):
    source = f"""
from gpu.host import DeviceContext
from gpu import global_idx

fn scale(values: UnsafePointer[Float32, MutAnyOrigin]):
    values[Int(global_idx.x)] *= 2.0

def main():
    with DeviceContext() as ctx:
        {LAUNCHES[launch]}
"""
    (out,) = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [1.0, 2.0, 3.0, 4.0])],
        4,
        suffix=".mojo",
    )
    assert out == [2.0, 4.0, 6.0, 8.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_mojo_pointers_marked_mutable_are_written(tmp_path, target):
    source = """
fn double_all(src: UnsafePointer[Float32, mut=False], dst: UnsafePointer[Float32, mut=True]):
    var i = Int(global_idx.x)
    if i < 4:
        dst[i] = src[i] * 2.0
"""
    _, out = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [1.0, 2.0, 3.0, 4.0]), ("f", [0.0] * 4)],
        4,
        suffix=".mojo",
    )
    assert out == [2.0, 4.0, 6.0, 8.0]
