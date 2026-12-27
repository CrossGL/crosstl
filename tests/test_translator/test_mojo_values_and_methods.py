"""Mojo arrays, compile-time names, structure methods and local pointers: CrossGL text, refusals and values."""

from __future__ import annotations

import shutil
import struct

import pytest

import crosstl
from crosstl.backend.import_refusals import MojoImportRefused
from tests.test_translator.test_memory_views import _run, _vulkan_runtime
from tools.coverage import execution, lowering

TARGETS = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}
HEADER = "from std.math import *\nfrom max.gpu import global_idx\n"
KERNEL = """
def probe(outp: UnsafePointer[Float32, MutAnyOrigin]):
    var i: Int = global_idx.x
"""

ARRAYS = """
comptime N = 3
comptime WIDE = N * 10 + 2 * N
comptime WEIGHTS: Array[Float32, 4] = [0.125, 0.25, 0.5, 1.0]
def total(v: Array[Float32, N]) -> Float32:
    var sum: Float32 = 0.0
    for x in v:
        sum += x
    return sum
def probe(outp: UnsafePointer[Float32, MutAnyOrigin]):
    var i: Int = global_idx.x
    var few = Array[Float32, N](fill=2.0)
    few[1] = Float32(i) + 5.0
    outp[0] = total(few)
    var grid = Array[Array[Float32, 3], 2](fill=Array[Float32, 3](fill=1.0))
    for r in range(2):
        for c in range(3):
            grid[r][c] = Float32(r * 3 + c)
    outp[1] = grid[1][0] * 100.0 + grid[0][2] * 10.0 + grid[1][2]
    var many = Array[Float32, WIDE](fill=few[1])
    many[35] = 1.0
    outp[2] = many[0] + many[34] * 10.0 + many[35] * 100.0
    many = Array[Float32, WIDE](fill=many[0] * 2.0)
    outp[3] = many[0] + many[35]
    var pair = Array[Float32, 2](1.0, 2.0)
    pair = Array[Float32, 2](pair[1], pair[0])
    outp[4] = pair[0] * 10.0 + pair[1]
    var table = materialize[WEIGHTS]()
    var same = table.copy()
    same[0] = 7.0
    outp[5] = table[0] + table[3] + same[0] + Float32(len(same))
    outp[6] = total(Array[Float32, N](1.0, 2.0, 4.0))
    var late = Array[Float32, 2](uninitialized=True)
    late[0], late[1] = few[0], few[2] + 1.0
    late[0], late[1] = late[1], late[0]
    outp[7] = late[0] * 10.0 + late[1]
"""

METHODS = """
comptime Real = Float32
comptime Duo = SIMD[DType.float32, 2]
@fieldwise_init
struct Point(Copyable, Movable):
    var x: Real
    var y: Real
    def __init__(out self, both: Float32):
        self.x = both
        self.y = both
    def __add__(self, other: Self) -> Self:
        return Self(self.x + other.x, self.y + other.y)
    def __mul__(self, scale: Float32) -> Self:
        return Self(self.x * scale, self.y * scale)
    def __rmul__(self, scale: Float32) -> Self:
        return self * scale
    def __neg__(self) -> Point:
        return Point(-self.x, -self.y)
    def __iadd__(mut self, other: Point):
        self.x += other.x
        self.y += other.y
    def __eq__(self, other: Point) -> Bool:
        return self.x == other.x and self.y == other.y
    def __getitem__(self, i: Int) -> Float32:
        return self.x if i == 0 else self.y
    def length2(self) -> Real:
        return self.dot(self)
    def dot(self, other: Self) -> Real:
        return self.x * other.x + self.y * other.y
    def grow(mut self, by: Float32 = 1.0):
        self.x += by
    @staticmethod
    def unit() -> Self:
        return Self(1.0, 0.0)
comptime ORIGIN = Point(0.5, 2.0)
comptime Place = Point
def probe(outp: UnsafePointer[Float32, MutAnyOrigin]):
    var i: Int = global_idx.x
    var a = Place(1.0, 2.0) + 2.0 * Point(both=3.0) * 0.5
    outp[0] = a.x * 10.0 + a.y
    a += Point.unit()
    a.grow(2.0)
    outp[1] = a[0] * 10.0 + a[1]
    var b = -a
    outp[2] = b.length2()
    outp[3] = Real(1.0) if b == a else Real(2.0)
    outp[4] = Real(1.0) if b != a else Real(2.0)
    var o = materialize[ORIGIN]()
    o.y *= 2.0
    outp[5] = o.x + o.y
    var h = Duo(1.0, 2.0)
    var v = h.join(Duo(3.0, Real(i) + 4.0)).slice[3, offset=1]()
    outp[6] = v[0] * 100.0 + v[1] * 10.0 + v[2]
    var c, d = o.x, h[1]
    c, d = d, c
    var p = UnsafePointer(to=outp[7])
    p[] = c * 10.0 + d
    p[] += gamma(h[1] + 3.0)
"""
EXPECTED = {
    ARRAYS: (9.0, 325.0, 155.0, 20.0, 21.0, 12.125, 7.0, 32.0),
    METHODS: (45.0, 75.0, 74.0, 2.0, 1.0, 4.5, 234.0, 44.5),
}


BLOCK = """
from max.gpu.primitives import block
def probe(fin: UnsafePointer[Float32, MutAnyOrigin], outp: UnsafePointer[Float32, MutAnyOrigin]):
    var i: Int = global_idx.x
    outp[i] = (block.sum[block_size=8](fin[i]) * 1000.0
        + block.prefix_sum[block_size=8, exclusive=True](fin[i])
        + block.broadcast[block_size=8](fin[i], 2) * 0.25)
"""


def _crossgl(tmp_path, source, target="cgl"):
    path = tmp_path / "kernel.mojo"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("source", [ARRAYS, METHODS], ids=["arrays", "methods"])
@pytest.mark.parametrize("target", TARGETS)
def test_values(tmp_path, target, source):
    [output] = _outputs(tmp_path, source, target, [bytes(32)])
    assert struct.unpack("<8f", output) == pytest.approx(EXPECTED[source])


@pytest.mark.parametrize("target", TARGETS)
def test_a_block_combines_its_values(tmp_path, target):
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    buffers = [struct.pack("<8f", *values), bytes(32)]
    _, output = _outputs(tmp_path, BLOCK, target, buffers)
    expected = [36000.0 + sum(values[:index]) + 0.75 for index in range(8)]
    assert struct.unpack("<8f", output) == pytest.approx(expected)


def _outputs(tmp_path, source, target, buffers):
    code = _crossgl(tmp_path, source, target)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(TARGETS[target])
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(TARGETS[target], code)
    assert assembly, code
    return _run(tmp_path, env, assembly, buffers)


@pytest.mark.parametrize("source", [ARRAYS, METHODS], ids=["arrays", "methods"])
@pytest.mark.parametrize("target", ["cuda", "hip", "metal", "opencl", "rust", "mojo"])
def test_targets_without_a_host_runtime_translate(tmp_path, target, source):
    assert _crossgl(tmp_path, source, target)


def test_the_outer_size_of_nested_arrays_comes_first(tmp_path):
    source = KERNEL + (
        "    var a = Array[Array[Float32, 3], 2](fill=Array[Float32, 3](fill=0.0))\n"
        "    outp[i] = a[1][2]\n"
    )
    assert "float[2][3] a" in _crossgl(tmp_path, source)


def test_a_local_name_hides_a_name_of_a_type(tmp_path):
    source = (
        "comptime Real = Float32\n"
        + KERNEL
        + ("    var Real: Float32 = 2.0\n    outp[i] = Real\n")
    )
    assert "float Real = 2.0;" in _crossgl(tmp_path, source)


@pytest.mark.parametrize(
    "statement, reason",
    [
        ("var a = Array[Float32, 3](1.0, 2.0)", "each of the 3 elements"),
        (
            "outp[i] = Array[Float32, 40](fill=1.0)[i]",
            "inside an expression",
        ),
        ("var a = outp.nothing(1)", "nothing"),
        (
            "outp[i] = block.sum[block_size=8](outp[i]) + block.sum[block_size=4](outp[i])",
            "fixes the kernel's workgroup size",
        ),
        (
            "outp[global_idx.y] = block.sum[block_size=8](outp[i])",
            "fixes the kernel's workgroup size",
        ),
    ],
)
def test_what_has_no_crossgl_form_is_refused(tmp_path, statement, reason):
    with pytest.raises(MojoImportRefused, match=reason):
        _crossgl(
            tmp_path,
            "from max.gpu.primitives import block\n" + KERNEL + f"    {statement}\n",
        )
