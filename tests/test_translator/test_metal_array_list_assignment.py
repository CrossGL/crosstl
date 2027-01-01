"""Array list assignments that depend on the original contents in Metal."""

import re

import crosstl

from .test_byte_address_buffers import _run_metal
from .test_spirv_array_constants import _compile


def test_metal_keeps_the_row_selected_before_the_first_store(tmp_path):
    source = tmp_path / "row.cgl"
    source.write_text("""
shader Row {
    struct Rows { int grid[2][2]; }
    compute {
        layout(local_size_x = 1) in;
        buffer int* data;
        void main() {
            Rows s;
            s.grid = {{0, 1}, {4, 5}};
            s.grid[s.grid[0][0]] = {s.grid[0][1], s.grid[0][0]};
            data[0] = s.grid[0][1];
            data[1] = s.grid[1][1];
        }
    }
}
""")
    metal = crosstl.translate(str(source), backend="metal", format_output=False)
    # The first write changes grid[0][0] to 1. The second must still write row zero.
    index = re.search(r"auto (\w+) = s\.grid\[0\]\[0\];", metal)
    assert index and f"s.grid[{index[1]}][" in metal, metal
    assert "s.grid[s.grid" not in metal
    _compile(tmp_path, "metal", metal)


def test_array_list_assignment_on_metal():
    from tests.conformance.cases import BY_ID

    case = BY_ID["x_array_list_assignment"]
    metal = crosstl.translate(str(case.src), backend="metal", format_output=False)
    guard = bytes.fromhex("d472036a") * 8
    original = case.inputs.tobytes() + guard
    expected = case.expected().tobytes()
    buffers = {"inp": original, "outp": b"\x5a" * len(expected) + guard}
    assert _run_metal(metal, buffers, threads=case.threads) == {
        "inp": original,
        "outp": expected + guard,
    }
