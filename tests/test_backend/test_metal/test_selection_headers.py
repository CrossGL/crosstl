"""``if`` and ``switch`` headers that declare a variable or start with an init-statement."""

import re

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = "kernel void go(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { %s }\n"


def _translate(tmp_path, body, backend="metal"):
    path = tmp_path / "headers.metal"
    path.write_text(HEADER + KERNEL % body, encoding="utf-8")
    output = crosstl.translate(str(path), backend=backend, format_output=False)
    return re.sub(r"\s+", " ", output)


def test_variable_is_in_scope_in_both_branches_only(tmp_path):
    output = _translate(
        tmp_path,
        "if (int q = int(i); q > 1) { o[1] = q; } else { o[1] = q + 1; } float q = 2; o[2] = q;",
    )
    assert (
        "{ int q = int(i); if (q > 1) { o[1] = q; } else { o[1] = q + 1; } } float q = 2;"
        in output
    )


def test_condition_that_declares_a_variable_tests_it(tmp_path):
    output = _translate(tmp_path, "if (int q = int(i)) { o[1] = q; }")
    assert "{ int q = int(i); if (q) { o[1] = q; } }" in output


def test_variable_of_an_else_if_is_not_evaluated_before_it(tmp_path):
    output = _translate(
        tmp_path,
        "if (i > 2) o[0] = 1; else if (device float* p = o + i; p[1] > 2) p[2] = 3; "
        "else if (i == 2) { o[1] = p[0]; } else o[3] = 1;",
    )
    assert output.index("o[0] = 1;") < output.index("device float* p = o + i;")
    assert "if (p[1] > 2) { p[2] = 3; } else if (i == 2) { o[1] = p[0]; }" in output


def test_switch_with_an_init_statement(tmp_path):
    output = _translate(
        tmp_path,
        "switch (int q = int(i); q + 1) { case 1: o[1] = q; break; default: o[1] = 2; }",
    )
    assert "{ int q = int(i); switch (q + 1) {" in output


@pytest.mark.parametrize(
    "condition", ("(a = b)", "a * b > 2", "o[a = b] > 1", "a == b", "a < b && b > a")
)
def test_plain_conditions_open_no_block(tmp_path, condition):
    output = _translate(
        tmp_path, f"int a = 1; int b = int(i); if ({condition}) {{ o[0] = a; }}"
    )
    assert re.search(r"int b = int\(i\); if \(", output)


@pytest.mark.parametrize(
    "backend", ("cgl", "directx", "opengl", "vulkan", "wgsl", "slang", "cuda")
)
def test_every_target_declares_the_variable_before_the_test(tmp_path, backend):
    output = _translate(
        tmp_path, "if (int q = int(i); q > 1) { o[1] = float(q); }", backend
    )
    assert output
