"""``++`` and ``--`` in front of another prefix operator, as in ``++*counter``."""

import pytest

import crosstl
from tests.test_translator import test_cuda_hip_matrix_helpers as host

SOURCE = """
__global__ void compute_main(float* o) {
    STATEMENT
}
"""
CALLER = """
static float* result;
void compute_main() { compute_main(result); }
"""
# What each statement leaves in memory that holds 10, 20 and 30.
CASES = [
    ("++*o;", [11, 20, 30]),
    ("--*(o + 1);", [10, 19, 30]),
    ("float a = ++*o; o[2] = a;", [11, 20, 11]),
    ("++*++o;", [10, 21, 30]),
    ("o[2] = -++*o;", [11, 20, -11]),
    ("o[2] = 1 - --*o;", [9, 20, -8]),
    ("++*&o[1];", [10, 21, 30]),
    ("++o[1]; *++o += 2;", [10, 23, 30]),
]


def translate(tmp_path, source, target):
    path = tmp_path / "program.cu"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("statement, expected", CASES)
def test_the_kernel_steps_what_the_pointer_refers_to(
    tmp_path, statement, expected, target
):
    code = translate(tmp_path, SOURCE.replace("STATEMENT", statement), target)
    results = host.run_on_host(tmp_path, code + CALLER, {"result": [10.0, 20.0, 30.0]})
    assert results["result"] == expected


def test_cuda_output_can_be_read_again(tmp_path):
    first = translate(tmp_path, SOURCE.replace("STATEMENT", "++(*o);"), "cuda")
    assert "++*o;" in first
    assert "++*o;" in translate(tmp_path, first, "cuda")


@pytest.mark.parametrize("target", ["metal", "opencl", "directx"])
def test_other_targets_step_the_element(tmp_path, target):
    code = translate(tmp_path, SOURCE.replace("STATEMENT", "++*(o + 1);"), target)
    parenthesized = translate(
        tmp_path, SOURCE.replace("STATEMENT", "++(*(o + 1));"), target
    )
    assert code == parenthesized
