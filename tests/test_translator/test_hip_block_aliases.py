"""HIP resolves each type alias in the block that declares it."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
struct First { int x; };
struct Second { int y; };
__global__ void lookup(int *out) {
    int i = int(threadIdx.x);
    typedef First T;
    typedef T Original;
    int value = 1;
    BLOCK
    T after;
    after.x = 3 * i;
    out[i] = after.x + value;
}
"""
INNER = """
typedef Second T;
T inside;
inside.y = i + 3;
Original kept;
kept.x = 2;
value += inside.y + kept.x;
"""
BLOCKS = [
    "{ INNER }",
    "if (i % 2 == 1) { INNER } else { T other; other.x = 7; value += other.x; }",
    "if (i % 2 == 0) { value += 7; } else { INNER }",
    "for (int n = 0; n < 1; ++n) { INNER }",
    "while (value == 1) { INNER }",
    "do { INNER } while (value == 1);",
    "switch (i) { case 1: INNER break; default: break; }",
]


def source(block):
    return SOURCE.replace("BLOCK", block.replace("INNER", INNER))


@pytest.mark.parametrize("block", BLOCKS)
def test_each_block_restores_the_enclosing_type(tmp_path, block):
    path = tmp_path / "aliases.hip"
    path.write_text(source(block))
    output = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "var inside: Second;" in output
    assert "var kept: First;" in output
    assert "var after: First;" in output
    if "T other" in block:
        assert "var other: First;" in output


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_shadowing_a_record_alias_in_one_branch(tmp_path, target):
    (out,) = kernel_values(
        tmp_path,
        source(BLOCKS[1]),
        target,
        [("i", [-77] * 68)],
        1,
        suffix=".hip",
        source_options={"threadgroup_size": (64, 1, 1)},
    )
    assert list(out) == [3 * i + (i + 6 if i % 2 else 8) for i in range(64)] + [-77] * 4


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_outer_scalar_alias_controls_integer_division(tmp_path, target):
    code = """
    __global__ void lookup(int *out) {
        int i = int(threadIdx.x);
        typedef int T;
        int add = 0;
        if (i % 2 == 1) {
            typedef float T;
            T inner = 5.5f;
            add = int(inner * 2);
        }
        T after = i;
        out[i] = int((after / 2) * 2) + add;
    }
    """
    (out,) = kernel_values(
        tmp_path,
        code,
        target,
        [("i", [-77] * 68)],
        1,
        suffix=".hip",
        source_options={"threadgroup_size": (64, 1, 1)},
    )
    assert list(out) == [i // 2 * 2 + 11 * (i % 2) for i in range(64)] + [-77] * 4
