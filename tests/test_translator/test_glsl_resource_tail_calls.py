"""A copied resource helper can call itself and another overload of its name."""

import re

import crosstl
from tests.kernel_value_helpers import run_code

SOURCE = """shader Rows {
    void advance(inout int x, int count, constant int* steps) {
        if (count <= 0) { return; }
        x += steps[0];
        if (count > 1) {
            advance(x, count - 1, steps);
        }
    }

    void advance(inout int x, constant int* steps) {
        advance(x, 3, steps);
    }

    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main(StructuredBuffer<int> steps @buffer(0), RWStructuredBuffer<int> result @buffer(1)) {
            int x = 0;
            advance(x, 17, steps);
            result[0] = x;
            advance(x, steps);
            result[1] = x;
        }
    }
}
"""


def generate(tmp_path, source=SOURCE):
    path = tmp_path / "tail.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend="opengl", format_output=False)


def test_only_the_self_call_loops_after_resource_specialization(tmp_path):
    code = generate(tmp_path)
    assert code.count("while (true)") == 1
    assert "continue;" in code
    # The successive values of count are loop state, not new bindings.
    definitions = re.findall(r"void advance\w*\([^;]*?\)\s*\{", code)
    assert len(definitions) == 2


def test_the_other_overload_still_calls_the_integer_helper(tmp_path):
    buffers = [("i", [3]), ("i", [-1, -1, -1])]
    values = run_code(tmp_path, "glsl", generate(tmp_path), buffers, 1)
    assert list(values[0]) == [3]
    assert list(values[1]) == [51, 60, -1]


def test_the_loop_can_reenter_with_a_data_dependent_count(tmp_path):
    # Carry a remaining distance into the next iteration, as in a nested
    # reduction that crosses the end of a dimension.
    source = SOURCE.replace("x += steps[0];", "x += 1;").replace(
        "count - 1", "count - steps[0]"
    )
    code = generate(tmp_path, source)
    assert code.count("while (true)") == 1
    assert "continue;" in code
    values = run_code(tmp_path, "glsl", code, [("i", [4]), ("i", [-1, -1])], 1)
    assert list(values[1]) == [5, 6]
