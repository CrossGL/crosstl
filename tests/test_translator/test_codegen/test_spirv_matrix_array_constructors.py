"""A scalar array-constructor argument becomes a diagonal matrix in SPIR-V."""

import shutil

import pytest

import crosstl
from tests.test_translator.test_codegen.test_shader_validation import run_validator


def _translate(tmp_path, declaration, *, module_scope=False):
    source = tmp_path / "probe.cgl"
    source.write_text(
        f"""
shader MatrixArray {{
    {f'const {declaration}' if module_scope else ''}
    buffer float* outp;
    compute {{
        layout(local_size_x = 1) in;
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            {'' if module_scope else declaration}
            outp[i] = values[0][1][1] + values[1][0][0];
        }}
    }}
}}
""",
        encoding="utf-8",
    )
    return crosstl.translate(str(source), backend="vulkan", format_output=False)


def _matrix_array_columns(assembly, opcode):
    definitions = {}
    for line in assembly.splitlines():
        tokens = line.split()
        if len(tokens) >= 3 and tokens[1] == "=":
            definitions[tokens[0]] = tokens[2:]

    (array_type,) = (
        result
        for result, operands in definitions.items()
        if operands[0] == "OpTypeArray"
        and definitions[operands[1]][0] == "OpTypeMatrix"
    )
    matrix_type = definitions[array_type][1]
    column_type = definitions[matrix_type][1]
    (matrix_ids,) = (
        operands[2:]
        for operands in definitions.values()
        if operands[:2] == [opcode, array_type]
    )

    matrices = []
    for matrix in matrix_ids:
        assert definitions[matrix][1] == matrix_type, assembly
        columns = []
        for column in definitions[matrix][2:]:
            assert definitions[column][1] == column_type, assembly
            columns.append(tuple(definitions[column][2:]))
        matrices.append(tuple(columns))
    return definitions, tuple(matrices)


def _validate_if_available(tmp_path, assembly):
    assembler = shutil.which("spirv-as")
    validator = shutil.which("spirv-val")
    if assembler and validator:
        source = tmp_path / "probe.spvasm"
        binary = tmp_path / "probe.spv"
        source.write_text(assembly, encoding="utf-8")
        run_validator(
            [assembler, "--target-env", "vulkan1.1", str(source), "-o", str(binary)]
        )
        run_validator([validator, "--target-env", "vulkan1.1", str(binary)])


def _matrix_constants(definitions, matrices):
    return tuple(
        tuple(tuple(float(definitions[item][2]) for item in column) for column in value)
        for value in matrices
    )


@pytest.mark.parametrize("module_scope", [False, True], ids=["local", "constant"])
@pytest.mark.parametrize(
    ("matrix", "arguments", "expected"),
    [
        ("mat2", "1.0, 2.0", (((1, 0), (0, 1)), ((2, 0), (0, 2)))),
        (
            "mat3",
            "1.0",
            (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, 0, 0),) * 3),
        ),
        (
            "mat2x3",
            "2.0, mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)",
            (((2, 0, 0), (0, 2, 0)), ((1, 2, 3), (4, 5, 6))),
        ),
    ],
    ids=["square", "zero-padded", "rectangular-mixed"],
)
def test_matrix_array_scalar_elements(
    tmp_path, module_scope, matrix, arguments, expected
):
    assembly = _translate(
        tmp_path,
        f"{matrix} values[2] = {matrix}[2]({arguments});",
        module_scope=module_scope,
    )
    opcode = "OpConstantComposite" if module_scope else "OpCompositeConstruct"
    definitions, matrices = _matrix_array_columns(assembly, opcode)

    assert _matrix_constants(definitions, matrices) == expected
    _validate_if_available(tmp_path, assembly)


def test_matrix_array_runtime_scalar_is_on_the_diagonal(tmp_path):
    assembly = _translate(
        tmp_path,
        "mat2 values[2] = mat2[2](outp[i]);",
    )
    definitions, matrices = _matrix_array_columns(assembly, "OpCompositeConstruct")
    first, second = matrices
    (diagonal, zero), (other_zero, other_diagonal) = first
    assert diagonal == other_diagonal
    assert definitions[diagonal][0] == "OpLoad"
    assert zero == other_zero
    assert float(definitions[zero][2]) == 0
    assert second == ((zero, zero), (zero, zero))
    _validate_if_available(tmp_path, assembly)


def test_constant_matrix_array_folds_a_scalar_expression(tmp_path):
    assembly = _translate(
        tmp_path, "mat2 values[2] = mat2[2](0.5 + 1.5);", module_scope=True
    )
    definitions, matrices = _matrix_array_columns(assembly, "OpConstantComposite")
    assert _matrix_constants(definitions, matrices) == (
        ((2, 0), (0, 2)),
        ((0, 0), (0, 0)),
    )
    _validate_if_available(tmp_path, assembly)
