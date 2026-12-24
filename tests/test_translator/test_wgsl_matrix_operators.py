"""Matrix arithmetic that WGSL has no operator for: matrix over matrix, and matrix with scalar.

``m + s`` is written column by column, which repeats the operands, so an operand with a side effect was refused, and so
was a matrix over a matrix. Both are calls of a helper function now, which evaluates each operand once.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.refusals import WGSLRefusal
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

PROGRAM = """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { float a[]; };
int calls = 0;
mat3 next(float x) { calls++; return mat3(x) + 1.0; }
vec3 axis() { calls++; return vec3(1.0, 2.0, 3.0); }
float num() { calls++; return float(calls); }
void store(int at, mat3 m) { for (int i = 0; i < 9; i++) { a[at + i] = m[i / 3][i % 3]; } }
void main() {
    if (gl_GlobalInvocationID.x > 0u) { return; }
    mat3 m = mat3(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8]);
    int k = int(a[1]);
    store(9, next(1.0) / 2.0);
    store(18, num() - m);
    mat3 z = m / next(3.0);
    z /= next(a[3]);
    z += num();
    store(27, z);
    z = matrixCompMult(next(2.0), m) * k - k;
    store(36, z);
    z = outerProduct(axis(), m[1]);
    store(45, z);
    a[54] = float(calls);
}
"""
FIRST = [float(value) for value in range(1, 10)]


def matrix(diagonal, other):
    return [diagonal if index % 4 == 0 else other for index in range(9)]


# calls is 2 when num() runs for the first time, and 5 the second time.
QUOTIENT = [
    value / a / b + 5.0 for value, a, b in zip(FIRST, matrix(4, 1), matrix(5, 1))
]
EXPECTED = [
    *matrix(1.0, 0.5),
    *(2.0 - value for value in FIRST),
    *QUOTIENT,
    *(factor * value * 2.0 - 2.0 for factor, value in zip(matrix(3, 1), FIRST)),
    *(row * column for column in (4.0, 5.0, 6.0) for row in (1.0, 2.0, 3.0)),
    7.0,
]


def translate(tmp_path, source, extension="comp"):
    path = tmp_path / f"program.{extension}"
    path.write_text(source.strip() + "\n", encoding="utf-8")
    return crosstl.translate(str(path), backend="wgsl", format_output=False)


def test_operands_are_evaluated_once_and_give_the_glsl_values(tmp_path):
    code = translate(tmp_path, PROGRAM)
    # One helper for each operator and operand type, however often it is used.
    assert code.count("fn crosstl_matrix_divide_mat3x3_f32(") == 1
    assert "fn crosstl_outer_product_mat3x3_f32(" in code
    if not (validators.available("wgsl") and validators.command("spirv-as")):
        pytest.skip("no WGSL compiler is installed")
    assembly = execution.as_spirv("wgsl", code)
    assert assembly, code
    (tmp_path / "program.spvasm").write_text(assembly, encoding="utf-8")
    binary = tmp_path / "program.spv"
    run_tool(["spirv-as", str(tmp_path / "program.spvasm"), "-o", str(binary)])
    (values,) = run_compute(tmp_path, binary, [("f", FIRST + [0.0] * 46)])
    assert values == pytest.approx(FIRST + EXPECTED)


SHADER = """
shader S {
    compute {
        buffer float* outp;
        void main() {
            mat2 m = mat2(outp[0]);
            mat2 n = mat2(outp[1]);
            mat2x3 wide = mat2x3(outp[2]);
            int k = 3;
            %s
            outp[0] = m[1].x;
        }
    }
}
"""


@pytest.mark.parametrize(
    ("statement", "written"),
    [
        ("m = m / n;", "m = crosstl_matrix_divide_mat2x2_f32(m, n);"),
        ("m /= n;", "m = crosstl_matrix_divide_mat2x2_f32(m, n);"),
        ("m = m + k;", "m = mat2x2<f32>(m[0] + f32(k), m[1] + f32(k));"),
        ("m -= 2u;", "m = mat2x2<f32>(m[0] - f32(2u), m[1] - f32(2u));"),
        # Operands that can be repeated need no helper.
        ("m = 1.0 / m;", "m = mat2x2<f32>(1.0 / m[0], 1.0 / m[1]);"),
        ("m += n;", "m += n;"),
    ],
)
def test_matrix_operator_forms(tmp_path, statement, written):
    code = translate(tmp_path, SHADER % statement, "cgl")
    assert written in code
    if validators.available("wgsl"):
        verdict = validators.validate("wgsl", code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("statement", ["m = m / wide;", "m /= wide;"])
def test_operands_of_other_types_are_refused(tmp_path, statement):
    with pytest.raises(WGSLRefusal, match="matrix of the same type"):
        translate(tmp_path, SHADER % statement, "cgl")


def test_a_split_stage_output_matrix_is_divided_by_column(tmp_path):
    source = """
#version 450
layout(location = 0) in vec4 p;
layout(location = 0) out mat2 frame;
void main() { gl_Position = p; frame = mat2(p.x); frame /= mat2(p.y) + 1.0; }
"""
    code = translate(tmp_path, source, "vert")
    assert "output.frame_0 /= " in code and "output.frame_1 /= " in code
    if validators.available("wgsl"):
        verdict = validators.validate("wgsl", code, "vertex")
        assert verdict.accepted, verdict.log
