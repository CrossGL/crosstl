"""CUDA and HIP conditions that declare a variable mean the same as the declaration written before them."""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

HEADERS = {
    "if": (
        "if (int t = o[1]) o[0] = t; else o[0] = t + 5;",
        "{ int t = o[1]; if (t) o[0] = t; else o[0] = t + 5; }",
    ),
    "else if": (
        "if (int t = o[1]) o[0] = t; else if (int s = o[2]) o[0] = s + t;",
        "{ int t = o[1]; if (t) o[0] = t; else { { int s = o[2]; if (s) o[0] = s + t; } } }",
    ),
    "two in a row": (
        "if (int t = o[1]) o[0] = t; if (int t = o[2]) o[0] = t;",
        "{ int t = o[1]; if (t) o[0] = t; } { int t = o[2]; if (t) o[0] = t; }",
    ),
    "same name outside": (
        "int t = 4; if (int t = o[1]) o[0] = t; o[1] = t;",
        "int t = 4; { int t = o[1]; if (t) o[0] = t; } o[1] = t;",
    ),
    "pointer": (
        "if (int* q = o + 1) o[0] = *q;",
        "{ int* q = o + 1; if (q) o[0] = *q; }",
    ),
    "braces": (
        "if (int t{o[1]}) o[0] = t;",
        "{ int t{o[1]}; if (t) o[0] = t; }",
    ),
    "init-statement": (
        "int t = 4; if (int t = o[1]; t > 1) o[0] = t; o[1] = t;",
        "int t = 4; { int t = o[1]; if (t > 1) o[0] = t; } o[1] = t;",
    ),
    "init-statement and condition": (
        "if (int n = o[2]; int t = o[n]) o[0] = t;",
        "{ int n = o[2]; int t = o[n]; if (t) o[0] = t; }",
    ),
    "switch": (
        "switch (int t = o[1]) { case 1: o[0] = t; break; default: o[0] = t + 1; }",
        "{ int t = o[1]; switch (t) { case 1: o[0] = t; break; default: o[0] = t + 1; } }",
    ),
    "switch with init-statement": (
        "switch (int t = o[1]; t + 1) { case 1: o[0] = t; }",
        "{ int t = o[1]; switch (t + 1) { case 1: o[0] = t; } }",
    ),
    "while": (
        "int i = 0; while (int t = o[i]) { i++; if (t == 2) continue; o[0] += t; }",
        "int i = 0; while (true) { int t = o[i]; if (!t) { break; } "
        "{ i++; if (t == 2) continue; o[0] += t; } }",
    ),
    "while without braces": (
        "while (int t = o[1]) o[1] = t - 1;",
        "while (true) { int t = o[1]; if (!t) { break; } { o[1] = t - 1; } }",
    ),
    "for": (
        "for (int i = 0; int t = o[i]; i++) { if (t == 2) continue; o[0] += t; }",
        "for (int i = 0; true; i++) { int t = o[i]; if (!t) { break; } "
        "{ if (t == 2) continue; o[0] += t; } }",
    ),
}
EXPRESSIONS = [
    "if (a * b) o[0] = 1;",
    "if (a & b) o[0] = 1;",
    "if (a * o[2] > 3) o[0] = 1;",
    "if ((b = o[1])) o[0] = 1;",
    "while (a * o[2]) o[2] = 0;",
    "for (int i = 0; a & o[i]; i++) o[2] = 0;",
    "switch (a * b) { case 1: o[0] = 1; }",
]


@pytest.fixture(params=["cu", "hip"])
def translate(request, tmp_path):
    def run(body, target="cgl"):
        path = tmp_path / f"kernel.{request.param}"
        path.write_text(f'extern "C" __global__ void k(int* o) {{ {body} }}')
        return crosstl.translate(str(path), backend=target, format_output=False)

    return run


@pytest.mark.parametrize("target", ["cgl", "metal", "hip"])
@pytest.mark.parametrize("declared, written_out", HEADERS.values(), ids=list(HEADERS))
def test_a_declared_condition_is_a_declaration_before_it(
    translate, target, declared, written_out
):
    code = translate(declared, target)
    assert "None" not in code
    assert code == translate(written_out, target)


@pytest.mark.parametrize("body", EXPRESSIONS)
def test_an_expression_is_no_declaration(translate, body):
    code = translate(f"int a = o[1]; int b = o[2]; {body}")
    assert code.count("var ") == 2 + body.count("int i")
    assert "break;" not in code


def test_every_iteration_declares_the_variable_again(translate):
    code = " ".join(translate("while (int t = o[1]) o[1] = t - 1;", "metal").split())
    assert "while (true) { int t = o[1]; if (!t) { break; } { o[1] = t - 1;" in code


# The step of a ``for`` is in the scope of the variable that its condition declares. The first four values of the
# buffer, which starts with zeros, as g++ compiles the source.
STEPS = {
    "variable outside with the same name": (
        "int t = 1; int i = 0;"
        "for (; int t = i < 4 ? 2 : 0; i += t) { o[0]++; if (i == 0) continue; o[3]++; }"
        "o[1] = i; o[2] = t;",
        [2, 4, 1, 1],
    ),
    "no variable outside": (
        "int i = 0;"
        "for (; int t = i < 4 ? 2 : 0; i += t) { o[0]++; if (i == 0) continue; o[3]++; }"
        "o[1] = i;",
        [2, 4, 0, 1],
    ),
    "written before a continue": (
        "int i = 0;"
        "for (; int t = i < 9 ? 2 : 0; i += t) { if (i == 0) { t = 3; continue; } t++; o[0]++; }"
        "o[1] = i;",
        [2, 9, 0, 0],
    ),
    "written without a continue": (
        "int i = 0; for (; int t = i < 9 ? 2 : 0; i += t) { t++; o[0] += t; } o[1] = i;",
        [9, 9, 0, 0],
    ),
    "a local of the body hides a name of the step": (
        "int i = 0;"
        "for (; int t = i < 9 ? 2 : 0; i += t) { { int i = 7; o[0] += i; if (i > t) continue; } o[3]++; }"
        "o[1] = i;",
        [35, 10, 0, 0],
    ),
    "break and continue": (
        "for (int i = 0; int t = 5 - i; i += t > 2 ? 1 : 2) {"
        " if (t == 4) continue; if (t == 3) break; o[0] += t; o[1] = i; } ",
        [5, 0, 0, 0],
    ),
    "switch": (
        "for (int i = 0; int t = 5 - i; i += t > 2 ? 1 : 2) {"
        " switch (t) { case 5: continue; case 4: o[0] += t; break; default: o[1] += t; } o[2] += t; }",
        [4, 5, 9, 0],
    ),
    "jumps of an inner loop": (
        "for (int i = 0; int t = 4 - i; i += t - t + 1)"
        " for (int j = 0; int m = 3 - j; j += m > 0) { if (m == 2) continue; if (t == 1) break; o[t - 1] += m; }",
        [0, 4, 4, 4],
    ),
    "name of the flag taken": (
        "int loop_ended = 3;"
        "for (int i = 0; int t = 5 - i; i += t > 2 ? 1 : 2) {"
        " if (t == 4) continue; if (t == 3) break; o[0] += loop_ended; }",
        [3, 0, 0, 0],
    ),
}

CALLER = """
float* o;
void compute_main() {
    int values[4] = {};
    k(values);
    for (int i = 0; i < 4; i++) o[i] = values[i];
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("body, expected", STEPS.values(), ids=list(STEPS))
def test_the_step_of_a_for_uses_the_declared_variable(
    tmp_path, translate, target, body, expected
):
    code = translate(body, target) + CALLER
    result = run_on_host(tmp_path, code, {"o": [0.0] * 4})["o"]
    assert result == expected
