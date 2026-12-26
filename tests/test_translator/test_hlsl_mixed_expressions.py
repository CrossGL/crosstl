"""C expressions of mixed widths, signs and kinds have C's values in HLSL output."""

import pytest

from tests.kernel_value_helpers import kernel_values

STATEMENTS = [
    # An operation on integers stays one where its result becomes a float.
    ("float", "(c ? 7 : a) / 2", 3.0),
    ("float", "(c ? 7 : a) & 6", 6.0),
    # Arms of a choice convert to one type before the comparison around them.
    ("int", "(short)(c && v) <= ((3u ? h : u) <= (int)(e))", 1),
    # ``bool`` operands compare and add as numbers.
    ("int", "(a > 1) + (v > 1)", 2),
    ("int", "(a > 1) < 1", 0),
    ("int", "(a > 1) + 2.5f > 3.0f", 1),
    # A choice between an integer and a float is a float.
    ("int", "(c ? f : 2) * 2", 5),
    ("int", "(signed char)f", 2),
]


@pytest.mark.parametrize("kind, expression, expected", STATEMENTS)
def test_values(tmp_path, kind, expression, expected):
    source = f"""
__global__ void k(int* o, float* q) {{
    int a = o[0]; int c = o[1]; unsigned u = o[2]; unsigned v = o[3];
    unsigned short h = o[4]; signed char e = o[5]; float f = q[0];
    {kind} z = {expression};
    q[1] = (float)z;
}}
"""
    values = kernel_values(
        tmp_path,
        source,
        "directx",
        [("i", [7, 1, -5, 5, 50000, -100]), ("f", [2.75, 0.0])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert values[1][1] == expected
