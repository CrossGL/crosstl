"""A variable that a loop writes has its first value in the first iteration only.

OpenGL output leaves out statements that no iteration reaches. ``for (k = 0; k < 4; k++) { if (k > 1) { break; } }`` lost
its ``break``, because ``k``, which is declared ahead of the loop, was taken to be 0 in every iteration.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """shader Ranges {{
    RWStructuredBuffer<int> count @binding(0);
    compute {{
        void main() {{
            int k = 0;
            int n = 0;
            ivec2 pair;
            {loop}
            count[0] = n;
            count[1] = k;
        }}
    }}
}}"""

# Each loop with the numbers of its iterations and the last value of ``k``.
LOOPS = {
    "step": ("for (k = 0; k < 4; k++) { if (k > 1) { break; } n++; }", 2, 2),
    "no condition": ("for (k = 0; ; k++) { if (k > 1) { break; } n++; }", 2, 2),
    "step in the body": (
        "for (k = 0; ; ) { if (!(k < 2)) { break; } k++; n++; }",
        2,
        2,
    ),
    "step in the condition": (
        "for (k = 0; k++ < 4; ) { if (k > 1) { break; } n++; }",
        1,
        2,
    ),
    "assigned by another start": (
        "for (int i = (k = 0); i < 4; i++) { if (k > 1) { break; } k++; n++; }",
        2,
        2,
    ),
    "declared vector": (
        "for (ivec2 c = ivec2(0, 0); c.x < 4; c.x++) { if (c.x > 1) { break; } n++; }",
        2,
        0,
    ),
    "assigned vector": (
        "for (pair = ivec2(0, 0); pair.x < 4; pair.x++) { if (pair.x > 1) { break; } n++; }",
        2,
        0,
    ),
    "two starts": (
        "for (k = 0, n = 0; k < 4; k++) { if (n > 1) { break; } n++; }",
        2,
        2,
    ),
    "continue": ("for (k = 0; k < 4; k++) { if (k > 1) { continue; } n++; }", 2, 4),
}


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize("name", LOOPS)
def test_a_loop_ends_where_its_source_does(tmp_path, name, target):
    loop, iterations, last = LOOPS[name]
    values = kernel_values(
        tmp_path, SOURCE.format(loop=loop), target, [("i", [9, 9])], 1, suffix=".cgl"
    )
    assert values == [[iterations, last]]


@pytest.mark.parametrize("name", [name for name in LOOPS if name != "continue"])
def test_opengl_keeps_the_break(tmp_path, name):
    source = tmp_path / "ranges.cgl"
    source.write_text(SOURCE.format(loop=LOOPS[name][0]))
    code = crosstl.translate(str(source), backend="opengl")
    assert code.count("break;") == 1


def test_opengl_still_leaves_out_what_no_iteration_reaches(tmp_path):
    source = tmp_path / "ranges.cgl"
    source.write_text(
        SOURCE.format(loop="for (k = 0; n < 4; n++) { if (k > 1) { break; } }")
    )
    assert "break;" not in crosstl.translate(str(source), backend="opengl")
