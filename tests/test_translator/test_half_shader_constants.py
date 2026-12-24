"""A ``half`` constant outside functions is computed at translation time.

``const half H = 1.0 / 3.0;`` was written as a call of the rounding helper, ``cgl_half_round(...)``. WGSL and SPIR-V
allow no function call there: naga rejected the output and the SPIR-V generator refused the program.
"""

import shutil
import subprocess
import textwrap

import numpy as np
import pytest

import crosstl
from crosstl.translator.semantics.half import _half_quotient

PROGRAM = textwrap.dedent("""
    shader Probe {
        const float K = 0.1;
        const int N = 3;
        %s
        buffer float* values;
        compute {
            %s
            layout(local_size_x = 1) in;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                values[i] = values[i] + float(%s);
            }
        }
    }
""")

VALIDATORS = {
    "wgsl": (["naga", "out.wgsl"],),
    "vulkan": (
        ["spirv-as", "--target-env", "vulkan1.1", "out.spvasm", "-o", "out.spv"],
        ["spirv-val", "--target-env", "vulkan1.1", "out.spv"],
    ),
}

CASES = [
    ("const half H = K;", 0.0999755859375),
    ("const half H = half(-K);", -0.0999755859375),
    ("const half H = K * 3.0;", 0.300048828125),
    ("const half H = 1.0 / 3.0;", 0.333251953125),
    ("const half H = N;", 3.0),
    ("const half H = half(N) / half(7.0);", 0.428466796875),
    ("const half A = half(K); const half H = A * A;", 0.0099945068359375),
    ("const half A = half(K); const half H = half(A + 1.0);", 1.099609375),
    ("half H = K;", 0.0999755859375),
]


def translate(tmp_path, backend, shader="", stage="", value="H"):
    path = tmp_path / "probe.cgl"
    path.write_text(PROGRAM % (shader, stage, value))
    output = crosstl.translate(str(path), backend=backend, format_output=False)
    (tmp_path / ("out.wgsl" if backend == "wgsl" else "out.spvasm")).write_text(output)
    for command in VALIDATORS[backend]:
        if shutil.which(command[0]):
            checked = subprocess.run(
                command, cwd=tmp_path, capture_output=True, text=True
            )
            assert checked.returncode == 0, checked.stdout + checked.stderr
    return output


@pytest.mark.parametrize("scope", ["shader", "stage"])
@pytest.mark.parametrize("declaration, expected", CASES)
def test_wgsl_writes_the_rounded_value(tmp_path, declaration, expected, scope):
    output = translate(tmp_path, "wgsl", **{scope: declaration})
    assert f" H: f32 = {expected};" in output
    assert "cgl_half" not in output


@pytest.mark.parametrize("scope", ["shader", "stage"])
@pytest.mark.parametrize("declaration, expected", CASES)
def test_spirv_accepts_the_constant(tmp_path, declaration, expected, scope):
    assert "OpFunctionCall" not in translate(tmp_path, "vulkan", **{scope: declaration})


@pytest.mark.parametrize("backend", ["wgsl", "vulkan"])
def test_components_and_elements_are_computed(tmp_path, backend):
    declarations = (
        "const half2 V = half2(K, 1.0); const half2 L = {K, N}; const half A[2] = {K, 1.0 / 3.0};"
        "const half B = half(K); const half2 W = half2(B, B * B);"
    )
    output = translate(tmp_path, backend, declarations, value="V.x + L.x + A[1] + W.y")
    if backend == "wgsl":
        for expected in (
            "const V: vec2<f32> = vec2<f32>(0.0999755859375, 1.0);",
            "const L: vec2<f32> = vec2<f32>(0.0999755859375, 3.0);",
            "const A: array<f32, 2> = array(0.0999755859375, 0.333251953125);",
            "const W: vec2<f32> = vec2<f32>(B, 0.0099945068359375);",
        ):
            assert expected in output


@pytest.mark.parametrize("backend", ["wgsl", "vulkan"])
def test_a_global_that_reads_a_variable_is_still_rounded_at_run_time(tmp_path, backend):
    output = translate(tmp_path, backend, "float G = 0.1; half H = G;")
    assert ("cgl_half_round" if backend == "wgsl" else "OpFunctionCall") in output


def test_quotients_are_rounded_once():
    values = [float(np.uint16(bits).view(np.float16)) for bits in range(1, 0x7C00, 173)]
    for a in values:
        with np.errstate(over="ignore"):
            expected = np.float64(a) / np.array(values)
            rounded = expected.astype(np.float16)
        for b, reference in zip(values, rounded):
            assert _half_quotient(a, b) == (
                float(reference) if np.isfinite(reference) else None
            )
    assert _half_quotient(1.0, 0.0) is None
