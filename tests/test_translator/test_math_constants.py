"""``M_PI`` and the other constants of C's ``<math.h>`` in Metal output, which has neither the names nor ``double``.

``x * M_PI`` in CUDA source gave an undeclared name, and ``sin(x * M_PI)`` was refused.
"""

import math
import re

import pytest

import crosstl
from tests.test_translator.double_values import assert_same_values, has_no_double
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host
from tools.coverage import validators

FLOATS = """
#include <math.h>
const float TWO_PI = 2 * M_PI;
struct Wave { float phase; };
__device__ float turn(float angle) { return angle > M_PI ? angle - 2 * M_PI : angle; }
__global__ void probe(float* fin, float* outp) {
    float table[2] = {M_PI, 2 * M_PI};
    auto angle = fin[0] * M_PI / 180.0;
    Wave wave;
    wave.phase = -M_PI_2;
    outp[0] = fin[0] * M_PI + (float)M_PI;
    outp[1] = turn(M_PI_4) + angle;
    outp[2] = table[1] + TWO_PI;
    outp[3] = fmaxf(M_SQRT2, fin[1]) + wave.phase;
    outp[4] = fin[1];
    outp[4] *= M_PI;
}
"""
# run_on_host calls the kernel compute_main and sets the global buffers it names.
CALLER = """
static float *fin, *outp;
void compute_main() { %s(fin, outp); }
"""


def translate(tmp_path, source, source_backend="cuda", backend="metal"):
    path = tmp_path / f"input.{ {'cuda': 'cu', 'metal': 'metal'}[source_backend] }"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), source_backend=source_backend, backend=backend, format_output=False
    )


def accept(output):
    if not validators.missing("metal"):
        verdict = validators.validate("metal", output, "compute")
        assert verdict.accepted, verdict.log


def test_float_arithmetic_has_literals(tmp_path):
    output = translate(tmp_path, FLOATS)
    assert not re.search(r"\bM_\w+|\bdouble\b", output)
    accept(output)
    # Metal's literals without a suffix are floats. CUDA output of the same code runs here as C++.
    again = translate(tmp_path, output, "metal", "cuda")
    kernel = re.search(r"__global__ void (\w+)\(", again).group(1)
    buffers = {"fin": [0.5, 1.0], "outp": [0.0] * 5}
    values = run_on_host(tmp_path, again + CALLER % kernel, buffers)["outp"]
    assert values == pytest.approx(
        [
            1.5 * math.pi,
            math.pi / 4 + math.pi / 360,
            4 * math.pi,
            math.sqrt(2) - math.pi / 2,
            math.pi,
        ],
        rel=1e-6,
    )


@pytest.mark.parametrize("call", ["sin(x * M_PI)", "sinf(x * M_PI)", "cos(M_PI)"])
def test_an_argument_is_a_float(tmp_path, call):
    source = "__global__ void probe(float* o) { float x = o[1]; o[0] = %s; }" % call
    output = translate(tmp_path, source)
    assert "3.141592653589793)" in output
    accept(output)


@pytest.mark.parametrize(
    "statement",
    ["double turn = 2 * M_PI; o[0] = turn;", "o[0] = (double)o[1] * M_PI;"],
)
def test_double_arithmetic_is_computed_in_integers(tmp_path, statement):
    source = "__global__ void probe(float* o) { %s }" % statement
    output = translate(tmp_path, source)
    assert has_no_double(output)
    accept(output)
    assert_same_values(tmp_path, source, [("f", [9.0, 1.1])], 1)


def test_a_name_the_program_declares_keeps_its_meaning(tmp_path):
    source = """
__global__ void probe(float* fin, float* outp) {
    outp[0] = fin[0] * M_PI;
    { float M_PI = 3.0f; outp[1] = fin[1] * M_PI; }
}
"""
    output = translate(tmp_path, source)
    assert "outp[0] = fin[0] * 3.141592653589793;" in output
    assert "outp[1] = fin[1] * M_PI;" in output
    accept(output)
