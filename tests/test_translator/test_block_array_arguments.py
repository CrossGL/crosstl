"""Whole arrays of a GLSL buffer block that functions write, return or choose between.

HLSL and Metal output hold the block as bytes, so such an array is no l-value there.
"""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values, run_code

SOURCE = """#version 450
layout(local_size_x = 1) in;
struct Item {{ {T} f[2]; int n; }};
layout(std430, binding = 0) buffer Block {{
    int i; uint calls; {T} b[3]; {T} c[3]; Item list[2]; {T} grid[2][2]; {T} o[3]; uint u;
}};
void turn(inout {T} m[3]) {{ {T} t = m[0]; m[0] = m[2]; m[2] = t; }}
void both(inout {T} m[2], inout {T} n[2]) {{ {T} t = m[0]; m[0] = n[1]; n[1] = t; }}
void fill(out {T} m[3], {T} x) {{ for (int j = 0; j < 3; j++) m[j] = x; }}
void rows(inout {T} m[2][2]) {{ {T} t = m[0][1]; m[0][1] = m[1][0]; m[1][0] = t; }}
int swap(inout {T} m[2]) {{ {T} t = m[0]; m[0] = m[1]; m[1] = t; return 1; }}
{T}[3] make({T} x, {T} y) {{ return {T}[3](x, y, x); }}
{T}[2] pair({T} x[2]) {{ {T} r[2]; r[0] = x[1]; r[1] = x[0]; return r; }}
{T}[3] get() {{ return c; }}
{T} take({T} m[3], int j) {{ return m[j]; }}
uint so_far = 0;
uint next() {{ return so_far++; }}
void main() {{ {statement} calls = so_far; }}
"""
WRITTEN = [
    "turn(b);",
    "both(list[i].f, list[1].f);",
    "both(grid[1], list[i].f);",
    "fill(c, b[1]);",
    "rows(grid);",
    "u = uint(swap(grid[1]));",
    "u += uint(swap(list[1].f)) + 2;",
    "if (swap(list[i].f) == 1) u = 3;",
    "for (int j = 0; j < 3; j += swap(grid[0])) o[j] = b[j];",
    "swap(grid[next()]);",
    "turn(c); b = c; turn(b);",
]
RETURNED = [
    "b = make(b[1], b[2]);",
    "list[i].f = pair(list[1].f);",
    "grid[next()] = pair(grid[next()]);",
    "b = get();",
]
CHOSEN = [
    "{T} m[3] = i > 0 ? b : c; o[0] = m[0];",
    "const {T} m[3] = i > 0 ? c : b; o[0] = m[0];",
    "{T} m[3] = i > 0 ? b : i > 1 ? make(b[0], b[1]) : c; o[0] = m[0];",
    "b = i > 0 ? b : c;",
    "if (i == 0) b = i > 0 ? b : c;",
]
# The reader of Metal cannot follow the array that these pass by value.
NOT_READ_BACK = {"list[i].f = pair(list[1].f);", "grid[next()] = pair(grid[next()]);"}
LANES = {"float": 1, "mat2": 4}


def _run(tmp_path, statement, target, element):
    source = SOURCE.format(T=element, statement=statement.replace("{T}", element))
    lanes = LANES[element]
    count = lanes * 17
    numbers = [struct.unpack("I", struct.pack("f", i + 1))[0] for i in range(count)]
    items = lanes * 6
    size = 2 * lanes + max(lanes // 2, 1)
    for index in range(2):
        # ``n``, and the padding behind it.
        start = items + index * size
        numbers[start + 2 * lanes : start + 2 * lanes] = [index] * (size - 2 * lanes)
    words = [0, 0, *numbers, 0, 0][: 4 + len(numbers)]
    buffers = [("I", words)]
    wanted = run_code(tmp_path, "glsl", source, buffers, 1)
    if target == "metal":
        path = tmp_path / "block.comp"
        path.write_text(source)
        source = crosstl.translate(str(path), backend="metal", format_output=False)
        options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
        got = kernel_values(
            tmp_path, source, "vulkan", buffers, 1, suffix=".metal", **options
        )
    else:
        layout = target == "directx"
        got = kernel_values(
            tmp_path, source, target, buffers, 1, suffix=".comp", dx_layout=layout
        )
    assert wanted[0] != words
    assert got == wanted


@pytest.mark.parametrize("element", LANES)
@pytest.mark.parametrize("target", ["directx", "metal", "slang", "vulkan"])
@pytest.mark.parametrize("statement", WRITTEN + RETURNED + CHOSEN)
def test_whole_arrays_of_a_block(tmp_path, statement, target, element):
    if target == "metal" and statement in NOT_READ_BACK:
        pytest.skip("the Metal output cannot be read back")
    _run(tmp_path, statement, target, element)


CHOSEN_STRUCTURES = """#version 450
layout(local_size_x = 1) in;
struct Item { vec2 f; int n; };
layout(std430, binding = 0) buffer Block { Item list[3]; float o[4]; };
float total(Item item, float x) { return item.f.x + x + item.f.y; }
Item make(float x) { return Item(vec2(x, 2.0), 7); }
void main() {
    int i = list[0].n;
    Item a = make(3.0);
    Item b = make(4.0);
    o[0] = total(i > 0 ? a : b, 1.0);
    o[1] = total(i > 0 ? list[0] : list[1], 1.0);
    list[2] = i > 0 ? list[0] : list[1];
    list[0] = i > 0 ? make(1.0) : a;
    o[2] += total(i > 0 ? a : b, 2.0);
}
"""


@pytest.mark.parametrize("target", ["directx", "slang", "vulkan"])
def test_values_of_a_chosen_structure_are_stored(tmp_path, target):
    ones = struct.unpack("4I", struct.pack("4f", 1.0, 2.0, 5.0, 6.0))
    words = [*ones[:2], 3, 0, *ones[2:], 4, 0] + [0] * 8
    buffers = [("I", words)]
    wanted = run_code(tmp_path, "glsl", CHOSEN_STRUCTURES, buffers, 1)
    layout = target == "directx"
    assert wanted == kernel_values(
        tmp_path, CHOSEN_STRUCTURES, target, buffers, 1, ".comp", dx_layout=layout
    )
