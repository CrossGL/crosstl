"""Mojo structures and kernels with compile-time parameters, item accessors with several indices, and numeric limits."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl")
LAUNCH = """
def main() raises:
    var ctx = DeviceContext()
    ctx.enqueue_function[{kernel}](grid_dim=1, block_dim=1)
"""

GRID = """
struct Grid[width: Int, T: DType = DType.float32]:
    var data: UnsafePointer[Scalar[Self.T]]

    fn __init__(out self, data: UnsafePointer[Scalar[Self.T]]):
        self.data = data

    fn __getitem__(self, row: Int, column: Int) -> Scalar[Self.T]:
        return self.data[row * Self.width + column]

    fn __setitem__(mut self, row: Int, column: Int, value: Scalar[Self.T]):
        self.data[row * width + column] = value

    @staticmethod
    fn area(rows: Int) -> Int:
        return rows * width
"""


def _values(tmp_path, source, target, buffers):
    return kernel_values(tmp_path, source, target, buffers, 1, suffix=".mojo")


@pytest.mark.parametrize("target", TARGETS)
def test_each_use_of_a_structure_has_its_own_values(tmp_path, target):
    source = GRID + """
fn first[w: Int](grid: Grid[w]) -> Float32:
    return grid[1, 0]

fn kernel(o: UnsafePointer[Float32], n: UnsafePointer[Int32]):
    var narrow = Grid[2](o)
    var wide = Grid[width=3, T=DType.int32](n)
    narrow[1, 1] = narrow[0, 1] + 10
    narrow[0, 0] += 0.5
    wide[1, 0] = wide[0, 2] * 2
    wide[0, 0] = Int32(Grid[4].area(5))
    o[4] = first[2](narrow)
""" + LAUNCH.format(kernel="kernel")
    floats, integers = _values(
        tmp_path, source, target, [("f", [1, 2, 3, 4, 0]), ("i", [5, 6, 7, 8])]
    )
    assert floats == [1.5, 2, 3, 12, 3]
    assert integers == [20, 6, 7, 14]


@pytest.mark.parametrize("target", TARGETS)
def test_a_launch_gives_the_kernel_its_parameters(tmp_path, target):
    source = """
fn scan[inclusive: Bool, n: Int](o: UnsafePointer[Float32]):
    var total: Float32 = 0
    for i in range(n + 1 if inclusive else n):
        total += o[i]
    o[0] = total
""" + LAUNCH.format(kernel="scan[True, 2]")
    (values,) = _values(tmp_path, source, target, [("f", [1, 2, 4, 8])])
    assert values == [7, 2, 4, 8]


@pytest.mark.parametrize("target", TARGETS)
def test_limits_of_the_number_types(tmp_path, target):
    source = """
fn kernel(o: UnsafePointer[Float32], p: UnsafePointer[Int32]):
    var best = Float32.MIN_FINITE
    var least = Scalar[DType.float32].MAX_FINITE
    var low = Int32.MAX
    for i in range(3):
        best = max(best, o[i])
        least = min(least, o[i])
        low = min(low, p[i])
    o[0] = best
    o[1] = least
    o[2] = Float32.MAX
    p[0] = low
    p[1] = Int32.MIN
    p[2] = Int32(Int8.MIN) + Int32(UInt16.MAX)
""" + LAUNCH.format(kernel="kernel")
    floats, integers = _values(
        tmp_path, source, target, [("f", [-3, -1, -2]), ("i", [9, 7, 8])]
    )
    assert floats == [-1, -3, float("inf")]
    assert integers == [7, -(2**31), 65535 - 128]


@pytest.mark.parametrize("target", TARGETS)
def test_conditions_on_strings_and_booleans_are_decided(tmp_path, target):
    source = """
fn combine[op: StringLiteral, negate: Bool = False](a: Float32, b: Float32) -> Float32:
    @parameter
    if op == "sum" and not negate:
        return a + b
    elif op == "max" or op == "min":
        return max(a, b) if op == "max" else min(a, b)
    else:
        return -(a + b)

fn kernel(o: UnsafePointer[Float32]):
    var a = o[0]
    var b = o[1]
    o[0] = combine["sum"](a, b)
    o[1] = combine["max"](a, b)
    o[2] = combine["min"](a, b)
    o[3] = combine["sum", True](a, b)
""" + LAUNCH.format(kernel="kernel")
    (values,) = _values(tmp_path, source, target, [("f", [2, 5, 0, 0])])
    assert values == [7, 5, 2, -7]


def test_an_index_with_a_call_is_not_evaluated_twice(tmp_path):
    path = tmp_path / "kernel.mojo"
    path.write_text(GRID + """
fn step(o: UnsafePointer[Float32]) -> Int:
    o[0] += 1
    return 1

fn kernel(o: UnsafePointer[Float32]):
    var grid = Grid[2](o)
    grid[step(o), 0] += 2
""" + LAUNCH.format(kernel="kernel"))
    with pytest.raises(ValueError, match="would call twice"):
        crosstl.translate(str(path), backend="metal")
