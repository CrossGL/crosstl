"""``M_PI`` of C and ``M_PI_F`` of Metal in the outputs whose compilers do not declare them.

``x * M_PI`` in CUDA source gave an undeclared name in Metal, Mojo, Slang and WGSL output, ``f32 * f64`` in Rust, and
GLSL that assigns a ``double`` to a ``float``. ``x * M_PI_F`` gave an undeclared name in CUDA, HIP and Mojo.
"""

import math
import re
import shutil
import subprocess

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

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
    outp[0] = sin(fin[0] * M_PI) + (float)M_PI;
    outp[1] = turn(M_PI_4) + angle;
    outp[2] = table[1] + TWO_PI;
    outp[3] = fmaxf(M_SQRT2, fin[1]) + wave.phase;
}
"""
DOUBLES = """
#include <math.h>
__device__ double area(double radius) { return M_PI * radius * radius; }
__global__ void probe(double* fin, double* outp) {
    double x = fin[0];
    double turn = 2 * M_PI;
    outp[0] = 2 * M_PI / x;
    outp[1] = area(M_PI);
    outp[2] = turn;
    outp[3] = x > M_PI ? M_PI : x;
}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]]) {
    outp[0] = fin[0] * M_PI_F;
    outp[1] = M_SQRT2_F;
}
"""
# run_on_host calls the kernel compute_main and sets the global buffers it names.
CALLER = """
static float *fin, *outp;
void compute_main() { probe(fin, outp); }
"""
NAMES = re.compile(r"\bM_\w+")
VALIDATORS = {
    "opengl": ("comp", ["glslangValidator", "--target-env", "opengl"]),
    "wgsl": ("wgsl", ["naga"]),
}


def translate(tmp_path, source, backend, source_backend="cuda"):
    path = tmp_path / f"input.{ {'cuda': 'cu', 'metal': 'metal'}[source_backend] }"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), source_backend=source_backend, backend=backend, format_output=False
    )


def validate(tmp_path, output, backend):
    suffix, command = VALIDATORS.get(backend, ("", [""]))
    if shutil.which(command[0]):
        path = tmp_path / f"output.{suffix}"
        path.write_text(output, encoding="utf-8")
        result = subprocess.run(
            [*command, str(path)], capture_output=True, text=True, cwd=tmp_path
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "backend", ["directx", "metal", "mojo", "opengl", "rust", "slang", "vulkan", "wgsl"]
)
def test_float_arithmetic_has_literals(tmp_path, backend):
    output = translate(tmp_path, FLOATS, backend)
    assert not NAMES.search(output)
    # Nothing in the program needs double precision.
    assert not re.search(r"\d(LF|lf|L|f64)\b|\bdouble\b|Float64", output)
    validate(tmp_path, output, backend)


@pytest.mark.parametrize(
    "backend, turn",
    [
        ("directx", "(2 * 3.14159265358979323846264338327950288L)"),
        ("opengl", "(2 * 3.14159265358979323846264338327950288LF)"),
        ("rust", "(2 * 3.14159265358979323846264338327950288f64)"),
        ("slang", "2 * 3.141592653589793lf"),
        ("mojo", "(2 * 3.141592653589793)"),
    ],
)
def test_double_arithmetic_stays_double(tmp_path, backend, turn):
    output = translate(tmp_path, DOUBLES, backend)
    assert not NAMES.search(output)
    # In the quotient and in the declaration of turn.
    assert output.count(turn) == 2
    validate(tmp_path, output, backend)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_cuda_and_hip_keep_the_names_of_c(tmp_path, backend):
    output = translate(tmp_path, FLOATS, backend)
    buffers = run_on_host(
        tmp_path, output + CALLER, {"fin": [0.5, 1.0], "outp": [0.0] * 4}
    )
    turned = math.pi / 4 + math.pi / 360
    assert buffers["outp"] == pytest.approx(
        [1 + math.pi, turned, 4 * math.pi, math.sqrt(2) - math.pi / 2], rel=1e-6
    )
    assert "auto angle = ((fin[0] * M_PI) / 180.0);" in output


@pytest.mark.parametrize("backend", ["cuda", "hip", "mojo"])
def test_constants_of_metal_are_literals(tmp_path, backend):
    output = translate(tmp_path, METAL, backend, "metal")
    assert not NAMES.search(output)
    if backend != "mojo":
        buffers = run_on_host(
            tmp_path, output + CALLER, {"fin": [2.0], "outp": [0.0] * 2}
        )
        assert buffers["outp"] == pytest.approx([math.tau, math.sqrt(2)])


@pytest.mark.parametrize("backend", ["metal", "opengl", "wgsl"])
def test_a_name_the_program_declares_keeps_its_meaning(tmp_path, backend):
    source = """
__global__ void probe(float* fin, float* outp) {
    outp[0] = fin[0] * M_PI;
    { float M_PI = 3.0f; outp[1] = fin[1] * M_PI; }
}
"""
    output = translate(tmp_path, source, backend)
    assert re.search(r"outp\[0\] = \(?fin\[0\] \* 3\.141592653589793", output)
    assert re.search(r"outp\[1\] = \(?fin\[1\] \* M_PI", output)
