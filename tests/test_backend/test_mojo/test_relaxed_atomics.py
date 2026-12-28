"""Read the result of a relaxed Mojo atomic before updating the same location."""

import pytest

import crosstl

_KERNEL = """from max.gpu import global_idx
from max.gpu.memory import AddressSpace
from std.atomic import Atomic, Ordering
from std.memory import stack_allocation


def probe(data: UnsafePointer[Int32, MutAnyOrigin]):
    var i: Int = global_idx.x
    var cell = stack_allocation[1, Int32, address_space=AddressSpace.SHARED]()
    cell[0] = data[i]
    var old = Atomic.fetch_add[ordering=Ordering.RELAXED](cell, 5)
    var first = Atomic.load[ordering=Ordering.RELAXED](cell)
    Atomic.max[ordering=Ordering.RELAXED](cell, 3)
    var second = Atomic.load[ordering=Ordering.RELAXED](cell)
    Atomic.min[ordering=Ordering.RELAXED](cell, 9)
    data[i] = old + first + second
"""


def _translate(tmp_path, source, backend="cgl"):
    path = tmp_path / "kernel.mojo"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_relaxed_results_take_the_type_of_the_shared_element(tmp_path):
    code = _translate(tmp_path, _KERNEL)
    assert code.count("atomicAdd(") == 1
    assert "int old = atomicAdd(cell[0], 5);" in code
    assert "int first = atomicLoad(cell[0]);" in code
    assert "int second = atomicLoad(cell[0]);" in code
    assert "memoryBarrier" not in code


@pytest.mark.parametrize(
    ("backend", "add", "load"),
    [
        ("opengl", "atomicAdd(", "atomicOr("),
        ("gles", "atomicAdd(", "atomicOr("),
        ("directx", "InterlockedAdd(", "InterlockedOr("),
        ("metal", "atomic_fetch_add_explicit(", "atomic_load_explicit("),
    ],
)
def test_relaxed_shared_results_reach_the_output(tmp_path, backend, add, load):
    code = _translate(tmp_path, _KERNEL, backend)
    assert code.count(add) == 1
    assert code.count(load) == 2


_UNSIGNED = """from max.gpu import global_idx
from std.atomic import Atomic, Ordering


def probe(data: UnsafePointer[UInt32, MutAnyOrigin]):
    var i: Int = global_idx.x
    var before = Atomic.fetch_sub[ordering=Ordering.RELAXED]((data + i).bitcast[Atomic[UInt32]]()[], 1)
    var after: UInt32 = Atomic.load[ordering=Ordering.RELAXED](data + i)
    after = Atomic.fetch_add[ordering=Ordering.RELAXED](data + i, before)
    data[i] = after + before
"""


def test_relaxed_fetch_sub_and_reassignment_keep_an_unsigned_buffer_type(tmp_path):
    code = _translate(tmp_path, _UNSIGNED)
    assert "uint before = atomicSub(data[i], 1);" in code
    assert "uint after = atomicLoad(data[i]);" in code
    assert "after = atomicAdd(data[i], before);" in code
    assert code.count("uint after") == 1
    assert "memoryBarrier" not in code
