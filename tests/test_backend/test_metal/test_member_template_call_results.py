"""Member-template arguments keep the result type of partially explicit free calls."""

import re

import pytest

import crosstl

SOURCE = """
#include <metal_stdlib>
using namespace metal;

template <typename Result, typename Input>
Result convert_value(Input value) { return static_cast<Result>(value); }

template <typename Value>
struct Combine {
    template <typename T>
    enable_if_t<is_integral_v<T>, T> operator()(T a, T b) thread {
        return a < b ? a : b;
    }
    template <typename T>
    enable_if_t<!is_integral_v<T>, T> operator()(T a, T b) thread {
        return a + b;
    }
};

kernel void run(device float* input [[buffer(0)]], device int* output [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    Combine<int> combine;
    output[i] = combine(convert_value<int>(input[i]), 7);
}
"""


@pytest.mark.parametrize("named_constraint", [False, True])
@pytest.mark.parametrize("backend", ["metal", "cgl"])
@pytest.mark.parametrize("result_type", ["int", "char", "float"])
def test_partial_free_call_types_a_member_template_argument(
    tmp_path, backend, result_type, named_constraint
):
    source = tmp_path / "combine.metal"
    text = SOURCE
    if named_constraint:
        text = text.replace("is_integral_v<T>", "integral_value_v<T>").replace(
            "template <typename Value>",
            "template <typename T>\n"
            "constexpr constant bool integral_value_v = is_integral_v<T>;\n\n"
            "template <typename Value>",
        )
    source.write_text(
        re.sub(r"\bint\b", result_type, text.replace(", 7)", ", int(7))"))
    )
    output = crosstl.translate(str(source), backend=backend, format_output=False)
    selected = "a + b" if result_type == "float" else "a < b ? a : b"
    rejected = "a < b ? a : b" if result_type == "float" else "a + b"
    assert selected in output
    assert rejected not in output
    assert "combine(" not in output
