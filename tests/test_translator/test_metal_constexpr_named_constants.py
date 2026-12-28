"""Metal's ``if constexpr`` on named constants of the program: which branch is kept, by the values it computes."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

SOURCE = """#include <metal_stdlib>
using namespace metal;
enum Kind { first = 1, second, count };
enum class Mode : uint { rows, columns };
constant bool fast = true;
constexpr constant uint lanes = 4;
constant int kinds = count;
constant constexpr Kind kind = second;
constant Mode mode = Mode::columns;
template <typename T> T pick(T x) {
  if constexpr (lanes > 2 && fast) { return x + 1; } else { return x.nothing; }
}
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  %s
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "body, expected",
    [
        ("o[i] = pick(o[i]);", 6.0),
        ("if constexpr (lanes == 2) { o[i] = 1; } else { o[i] = 2; }", 2.0),
        ("if constexpr (!fast) { o[i] = 1; } o[i] *= 2;", 10.0),
        ("if constexpr (kind == second) { o[i] = 1; } else { o[i] = 2; }", 1.0),
        ("if constexpr (mode == Mode::rows) { o[i] = 1; } else { o[i] = 2; }", 2.0),
        ("if constexpr (kinds == 3) { o[i] = 1; } else { o[i] = 2; }", 1.0),
        # The local constant hides the one of the program.
        (
            "const bool fast = false; if constexpr (fast) { o[i] = 1; } else { o[i] = 2; }",
            2.0,
        ),
    ],
)
def test_a_named_constant_chooses_the_branch(tmp_path, target, body, expected):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE % body)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    (written,) = run_code(tmp_path, VALUE_TARGETS[target], code, [("f", [5.0])], 1)
    assert written == [expected]


def test_a_constant_that_the_host_sets_is_refused(tmp_path):
    path = tmp_path / "k.metal"
    source = SOURCE % "if constexpr (chosen) { o[i] = 1; }"
    declared = "constant bool chosen [[function_constant(0)]];"
    path.write_text(
        source.replace("constant bool fast", f"{declared}\nconstant bool fast")
    )
    with pytest.raises(ValueError, match="if constexpr branch"):
        crosstl.translate(str(path), backend="metal", format_output=False)
