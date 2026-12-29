"""Metal's SIMD-group functions on integers of every size, with the values each target computes."""

import itertools
import math
import operator
from functools import reduce

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

THREADS = 8
VALUES = [205, -7, 3, 118, 90, 45, -128, 77]
BITS = {"char": 8, "uchar": 8, "short": 16, "ushort": 16, "long": 64, "ulong": 64}
TYPES = ["uchar", "char3", "short", "ushort2", "long", "ulong2"]
MOVES = [
    "simd_broadcast(a, 1)",
    "simd_broadcast_first(a)",
    "simd_shuffle(a, ushort(l ^ 1))",
    "simd_shuffle_xor(a, 2)",
    "simd_shuffle_rotate_up(a, 1)",
    "simd_shuffle_rotate_down(a, 3)",
    "simd_shuffle_and_fill_up(a, b, 1)",
    "simd_shuffle_and_fill_down(a, b, 2)",
    "quad_broadcast(a, 2)",
    "quad_shuffle_xor(a, 1)",
]
SUMS = [
    "simd_sum(a)",
    "simd_product(a)",
    "simd_prefix_inclusive_sum(a)",
    "simd_prefix_exclusive_product(a)",
    "simd_min(a)",
    "simd_xor(a)",
    "quad_product(a)",
    "quad_max(a)",
    "quad_and(a)",
]


def split(name):
    lanes = int(name[-1]) if name[-1].isdigit() else 1
    return name.rstrip("0123456789"), lanes


def wrapped(value, scalar):
    bits = BITS[scalar]
    value &= (1 << bits) - 1
    return value - (1 << bits) if scalar[0] != "u" and value >> (bits - 1) else value


def program(name, functions):
    scalar, lanes = split(name)
    parts = "xyz"[:lanes]
    scale = " * 0x100000001L" if BITS[scalar] == 64 else ""

    def operand(offset):
        values = ", ".join(
            f"{scalar}((long(v[i]) + {offset + place}){scale})"
            for place in range(lanes)
        )
        return f"{name}({values})"

    writes = []
    for place, function in enumerate(functions):
        writes.append(f"  {{ {name} r = {function};")
        for lane, part in enumerate(parts):
            value = f"r.{part}" if lanes > 1 else "r"
            slot = f"(i * {len(functions)} + {place}) * 6 + {2 * lane}"
            writes.append(
                f"    o[{slot}] = uint({value}); o[{slot} + 1] = uint(ulong({value}) >> 32);"
            )
        writes.append("  }")
    body = "\n".join(writes)
    return f"""#include <metal_stdlib>
using namespace metal;
kernel void k(device uint* o [[buffer(0)]], device const int* v [[buffer(1)]], device uint* size [[buffer(2)]],
              uint i [[thread_position_in_grid]], ushort l [[thread_index_in_simdgroup]],
              ushort n [[threads_per_simdgroup]]) {{
  {name} a = {operand(0)}, b = {operand(20)};
  size[i] = n * 16 + l;
{body}
}}
"""


def results(tmp_path, name, functions, target):
    """The size of a SIMD-group and, for each function, each thread's components."""
    _scalar, lanes = split(name)
    out, _values, sizes = kernel_values(
        tmp_path,
        program(name, functions),
        target,
        [
            ("I", [0] * (THREADS * len(functions) * 6)),
            ("i", VALUES),
            ("I", [0] * THREADS),
        ],
        1,
        source_options={"threadgroup_size": (THREADS, 1, 1)},
    )
    size = sizes[0] // 16
    if sizes != [size * 16 + thread % size for thread in range(THREADS)] or size < 4:
        pytest.skip("the driver does not number the lanes of a subgroup in order")
    read = {}
    for place, function in enumerate(functions):
        starts = [(i * len(functions) + place) * 6 for i in range(THREADS)]
        read[function] = [
            [out[at + 2 * n] | out[at + 2 * n + 1] << 32 for n in range(lanes)]
            for at in starts
        ]
    return size, read


def groups(name, size, offset=0):
    """The operand of each thread's component, one list for each component and SIMD-group."""
    scalar, lanes = split(name)
    scale = 0x100000001 if BITS[scalar] == 64 else 1
    for lane in range(lanes):
        values = [wrapped((v + offset + lane) * scale, scalar) for v in VALUES]
        for first in range(0, THREADS, size):
            yield lane, first, values[first : first + size]


def moved(function, a, b, size):
    ab, ba = a + b, b + a
    return {
        MOVES[0]: [a[1]] * size,
        MOVES[1]: [a[0]] * size,
        MOVES[2]: [a[n ^ 1] for n in range(size)],
        MOVES[3]: [a[n ^ 2] for n in range(size)],
        MOVES[4]: [a[(n - 1) % size] for n in range(size)],
        MOVES[5]: [a[(n + 3) % size] for n in range(size)],
        MOVES[6]: ba[size - 1 : 2 * size - 1],
        MOVES[7]: ab[2 : size + 2],
        MOVES[8]: [a[n & ~3 | 2] for n in range(size)],
        MOVES[9]: [a[n ^ 1] for n in range(size)],
    }[function]


def summed(function, a, size):
    quads = [a[n & ~3 : (n & ~3) + 4] for n in range(size)]
    return {
        SUMS[0]: [sum(a)] * size,
        SUMS[1]: [math.prod(a)] * size,
        SUMS[2]: list(itertools.accumulate(a)),
        SUMS[3]: [math.prod(a[:n]) for n in range(size)],
        SUMS[4]: [min(a)] * size,
        SUMS[5]: [reduce(operator.xor, a)] * size,
        SUMS[6]: [math.prod(quad) for quad in quads],
        SUMS[7]: [max(quad) for quad in quads],
        SUMS[8]: [reduce(operator.and_, quad) for quad in quads],
    }[function]


def check(name, size, read, expected):
    scalar, lanes = split(name)
    for function, found in read.items():
        wanted = [[None] * lanes for _ in range(THREADS)]
        for (lane, first, a), (_lane, _first, b) in zip(
            groups(name, size), groups(name, size, 20)
        ):
            for n, value in enumerate(expected(function, a, b)):
                wanted[first + n][lane] = wrapped(value, scalar) & ((1 << 64) - 1)
        assert found == wanted, function


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang"])
def test_values_of_other_threads(tmp_path, target, name):
    size, read = results(tmp_path, name, MOVES, target)
    check(name, size, read, lambda function, a, b: moved(function, a, b, size))


@pytest.mark.parametrize("name", [name for name in TYPES if "long" not in name])
@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang"])
def test_sums_and_products_wrap_at_the_size_of_the_type(tmp_path, target, name):
    size, read = results(tmp_path, name, SUMS, target)
    check(name, size, read, lambda function, a, _b: summed(function, a, size))


def test_opengl_needs_no_extension_for_64_bit_shuffles(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
kernel void k(device long* v [[buffer(0)]], device uchar* c [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  v[i] = simd_shuffle_down(v[i], 1);
  c[i] = simd_sum(c[i]);
}
""")
    code = crosstl.translate(str(path), "opengl", format_output=False)
    assert "subgroup_extended_types" not in code
    assert "uvec2 x = subgroupShuffleDown(" in code
    assert "bitfieldExtract(subgroupAdd(" in code
