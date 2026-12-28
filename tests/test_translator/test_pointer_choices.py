"""Metal pointers that a condition chooses: in place, and by a function with several returns."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [name for name in VALUE_TARGETS if name != "rust"]
FUNCTIONS = """#include <metal_stdlib>
using namespace metal;
const device float* row(const device float* m, int i) {
  if (i < 0) return m;
  int k = 4 * i;
  return &m[k];
}
device float* pick(device float* a, device float* b, bool c) {
  if (c) { return a; } else { return b + 1; }
}
const device float* level(const device float* m, uint n) {
  if (n == 0) {
    return m + 1;
  } else if (n == 1) {
    uint wide = n * 8;
    return m + wide;
  }
  return m + 2 * n;
}
constant float low[3] = {1, 2, 3};
constant float high[4] = {4, 5, 6, 7};
constant float* table(int i) { if (i == 0) return low; return high + 1; }
float sum(constant float* t, int n) { float s = 0; for (int i = 0; i < n; i++) s += t[i]; return s; }
float first(const device float* t) { return t[0] + t[1]; }
kernel void run(device float* o [[buffer(0)]], device float* w [[buffer(1)]], const device float* m [[buffer(2)]],
                uint id [[thread_position_in_grid]]) {
"""

FORMS = {
    "written_in_place": (
        "(id == 0 ? o : w)[1] = 2; (id > 0 ? o : w + 1)[2] = 3; o[2] = (id == 0 ? m : o)[5];",
        {1: 2, 2: 5},
        {3: 3},
    ),
    "read_through": (
        "*(id == 0 ? o + 3 : w) = 2; o[0] = *(id == 1 ? m : m + 4);",
        {3: 2, 0: 4},
        {},
    ),
    "one_buffer": ("(id > 2 ? o + 1 : o)[id] = 5;", {0: 5}, {}),
    "returned": (
        "const device float* r = row(m, 1); o[1] = r[2] + *row(m, int(id) - 1) + row(m, 2)[id];",
        {1: 6 + 0 + 8},
        {},
    ),
    "returned_of_two": (
        "pick(o, w, id == 0)[1] = 2; device float* p = pick(o, w, id == 1); p[0] = 3; *pick(o, w, true) = 9;",
        {1: 2, 0: 9},
        {1: 3},
    ),
    "returned_of_three": (
        "o[0] = level(m, id)[0]; o[1] = level(m, id + 1)[1]; o[2] = *level(m, id + 2);",
        {0: 1, 1: 9, 2: 4},
        {},
    ),
    "returned_table": (
        "constant float* t = table(id); o[0] = t[2]; o[1] = table(id + 1)[1]; o[2] = *table(1);",
        {0: 3, 1: 6, 2: 5},
        {},
    ),
    "passed": (
        "o[0] = sum(id > 0 ? low : high, 2); o[1] = sum(table(id), 3); o[2] = first(id == 0 ? m + 3 : m);",
        {0: 9, 1: 6, 2: 7},
        {},
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", FORMS)
def test_chosen_pointer_reaches_its_buffer(tmp_path, name, target):
    body, output, written = FORMS[name]
    buffers = [("f", [0] * 8), ("f", [0] * 8), ("f", range(16))]
    values = kernel_values(
        tmp_path, f"{FUNCTIONS}  {body}\n}}\n", target, buffers, 1, dx_layout=True
    )
    assert list(values[0]) == [output.get(index, 0) for index in range(8)]
    assert list(values[1]) == [written.get(index, 0) for index in range(8)]


def test_an_uncalled_function_that_returns_a_pointer_is_left_out(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(FUNCTIONS + "  o[0] = 1;\n}\n")
    output = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "row" not in output


def test_choices_of_values_stay(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(
        FUNCTIONS + "  float3 a = 1, b = 2;\n  o[0] = (id == 0 ? a : b)[1];\n}\n"
    )
    output = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "cgl_load" not in output


def test_a_function_with_an_effect_keeps_its_call(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
device float* step(device float* p, thread int& n) { if (n > 1) return p; n++; return p + n; }
kernel void run(device float* o [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  int n = 0; step(o, n)[0] = 1; o[4] = n;
}
""")
    with pytest.raises(TranslationDiagnostic):
        crosstl.translate(str(path), backend="directx", format_output=False)
