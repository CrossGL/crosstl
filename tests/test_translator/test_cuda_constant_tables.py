"""Pointers into the ``__constant__`` tables of CUDA programs, and rows of them."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# ``c[row][column]`` holds ``10 * row + column``.
ROWS, COLUMNS = 3, 4
ACCESSES = {
    "elements": "o[i] = c[i % 3][i & 3];",
    "row pointer": "const uint* d = c[i % 3]; o[i] = d[i & 3];",
    "element address": "uint* d = &c[i % 3][0]; o[i] = d[i & 3];",
    "advanced pointer": "const uint* d = &c[i % 3][0]; d += i & 3; o[i] = *d;",
    "helper": "o[i] = pick(c[i % 3], i & 3);",
    "whole row in a loop": (
        "uint s = 0; for (int k = 0; k < 4; ++k) s += c[i % 3][k]; o[i] = s;"
    ),
}
EXPECTED = {
    "whole row in a loop": [40 * (i % 3) + 6 for i in range(8)],
}


def _source(access, table="c[3][4]"):
    return f"""
typedef unsigned int uint;
__constant__ uint {table};
__device__ uint pick(const uint* row, uint column) {{ return row[column]; }}
__global__ void k(uint* o) {{
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 8) {{ {access} }}
}}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("access", ACCESSES)
def test_a_table_gives_the_values_of_its_rows(tmp_path, access, target):
    # Every element takes 16 bytes of a constant block. WGSL output has a storage buffer without gaps.
    gap = [] if target == "wgsl" else [99, 99, 99]
    table = [
        value
        for row in range(ROWS)
        for column in range(COLUMNS)
        for value in (10 * row + column, *gap)
    ]
    _table, out = kernel_values(
        tmp_path,
        _source(ACCESSES[access]),
        target,
        [("I", table), ("I", [0] * 8)],
        8,
        suffix=".cu",
    )
    assert out == EXPECTED.get(access, [10 * (i % ROWS) + (i & 3) for i in range(8)])


@pytest.mark.parametrize("target", [*VALUE_TARGETS, "metal", "opencl", "hip"])
@pytest.mark.parametrize("access", ACCESSES)
def test_a_table_is_read_in_every_target(tmp_path, access, target):
    path = tmp_path / "table.cu"
    path.write_text(_source(ACCESSES[access]))
    assert crosstl.translate(str(path), backend=target, format_output=False)
