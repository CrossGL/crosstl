"""A parenthesized variable before ``+`` or ``-`` in HLSL input.

``(a) + b`` was read as the cast of ``+b`` to a type ``a``, which no target compiles.
"""

import shutil

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool

SOURCE = """
#define TERM(v) (v)
typedef float real;
typedef int row[2];
using whole = int;
struct Sum { float total; };
enum class Mode { First, Second };
enum { LOW, HIGH = 3 };
static const float SCALE = 2.0;
cbuffer Settings : register(b0) { float unused; };
RWStructuredBuffer<float> value : register(u0);
RWStructuredBuffer<float> outp : register(u1);
template<typename T> T negate(T x) { return (T)-x; }
float shift(in float a, float b) { return (a) - b; }
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    float a = value[tid.x], b = 3.0;
    float v[2] = {a, b};
    int i = 1;
    Sum s = {a};
    float r = (a) + b;
    r += ((a) - b) * 10.0;
    r += ((v[1])+(v[0])) * 100.0;
    r += (TERM(a)-TERM(b)) * 1000.0;
    r += ((SCALE) + (value[tid.x])) * 10000.0;
    (i)++;
    r += ((i) - (HIGH)) + ((LOW) - 1) * 4.0 + shift(a, b);
    r += (real)-1.25 + (real)+a + (whole)-2.75 + (float)-(int)+i + negate(a) + (s.total) + 1.0;
    outp[tid.x] = r;
}
"""
RUNS = {
    "directx": ["dxc", "-T", "cs_6_2", "-E", "CSMain", "-spirv"],
    "opengl": ["glslangValidator", "--target-env", "vulkan1.1", "-S", "comp"],
}


def _translate(tmp_path, backend):
    path = tmp_path / "program.hlsl"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _expected(a):
    b, i = 3.0, 2
    r = (a + b) + (a - b) * 10 + (b + a) * 100 + (a - b) * 1000 + (2.0 + a) * 10000
    r += (i - 3) + (0 - 1) * 4 + (a - b)
    return r - 1.25 + a - 2 - i - a + a + 1.0


def test_a_variable_in_parentheses_is_an_operand(tmp_path):
    code = _translate(tmp_path, "cgl")
    for text in ("a + b", "a - b", "v[1] + v[0]", "SCALE + value[tid.x]", "i++"):
        assert text in code, code
    for text in ("real(-1.25)", "real(+a)", "whole(-2.75)"):
        assert text in code, code


@pytest.mark.parametrize("backend", list(RUNS))
def test_the_operations_compute_the_hlsl_values(tmp_path, backend):
    code = _translate(tmp_path, backend)
    command = RUNS[backend]
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    shader, binary = tmp_path / "target.txt", tmp_path / "target.spv"
    shader.write_text(code, encoding="utf-8")
    if backend == "directx":
        command = [*command, "-fspv-target-env=vulkan1.1", str(shader), "-Fo"]
    else:
        command = [*command, str(shader), "-o"]
    run_tool([*command, str(binary)])
    values = [1.0, 2.0, 5.5]
    result = run_compute(tmp_path, binary, [("f", values), ("f", [0.0] * 3)])
    assert result[1] == [_expected(a) for a in values]
