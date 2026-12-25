"""Mojo's LayoutTensor as the pointer and element numbers it computes."""

import pytest

import crosstl
from crosstl.translator.refusals import TargetRefusal
from tests.kernel_value_helpers import kernel_values

HEADER = """from layout import Layout, LayoutTensor
from max.gpu import global_idx, barrier
from max.gpu.memory import AddressSpace
comptime ROWS = 2
comptime rows_first = Layout.row_major(ROWS, 3)
alias Tile = LayoutTensor[DType.float32, rows_first, MutAnyOrigin]
"""


def test_values_of_every_layout(tmp_path):
    source = HEADER + """
def corner(t: Tile, i: Int) -> Float32:
    return t[i, t.dim[1]() - 1][0]

def k(o: Tile, p: UnsafePointer[Float32, MutAnyOrigin]):
    var i = global_idx.x
    comptime columns_first = Layout.col_major(3, 2)
    var tile = LayoutTensor[DType.float32, columns_first, MutAnyOrigin, address_space=AddressSpace.SHARED].stack_allocation()
    var cube = LayoutTensor[DType.float32, Layout.row_major(2, 2, 2), MutAnyOrigin](p)
    tile[2, 1] = cube[1, 0, 1]
    tile[i, 0] = Float32(tile.dim(0) * 10 + tile.size())
    tile[i, 0] += cube[i, 1, i][0]
    barrier()
    o[0, 0] = tile[2, 1][0] * 100 + tile[0, 0]
    o[1, i] = tile.ptr[5]
    o[1, 1] = corner(o, 0)
"""
    buffers = [
        ("f", [0.0, 0.0, 7.0, 0.0, 0.0, 9.0]),
        ("f", [float(i) for i in range(1, 9)]),
    ]
    out, _values = kernel_values(tmp_path, source, "vulkan", buffers, 1, ".mojo")
    # cube[1, 0, 1] is element 5 of p, cube[0, 1, 0] element 2; tile[2, 1] is element 5 of the tile.
    assert out == [639.0, 0.0, 7.0, 6.0, 7.0, 9.0]


@pytest.mark.parametrize(
    "target", ["opengl", "directx", "wgsl", "cuda", "rust", "mojo"]
)
def test_a_shared_tensor_is_a_workgroup_array(tmp_path, target):
    path = tmp_path / "kernel.mojo"
    path.write_text(HEADER + """
def k(o: UnsafePointer[Float32, MutAnyOrigin]):
    var tile = LayoutTensor[DType.float32, rows_first, MutAnyOrigin, address_space=AddressSpace.SHARED].stack_allocation()
    tile[1, 2] = Float32(global_idx.x)
    o[global_idx.x] = tile[1, 2][0]
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "tile[5]" in code


@pytest.mark.parametrize(
    ("statement", "reason"),
    [
        ("o[0] = t[1][0]", "2 dimensions and is read with 1 indices"),
        ("o[0] = t.distance(o)", "tensor member 'distance'"),
        (
            "var u = LayoutTensor[DType.float32, Layout.row_major(n, 3), MutAnyOrigin](o)",
            "known at compile time",
        ),
        (
            "var u = LayoutTensor[DType.float32, rows_first, MutAnyOrigin, element_layout=rows_first](o)",
            "a tensor of numbers",
        ),
    ],
)
def test_other_tensors_are_refused(tmp_path, statement, reason):
    path = tmp_path / "kernel.mojo"
    path.write_text(HEADER + f"""
def k(o: UnsafePointer[Float32, MutAnyOrigin], t: Tile, n: Int):
    var i = global_idx.x
    {statement}
""")
    with pytest.raises((TargetRefusal, ValueError), match=reason):
        crosstl.translate(str(path), backend="vulkan", format_output=False)
