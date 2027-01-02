"""CrossGL bit operations require integer operands before lowering."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

from .test_crossgl_check import program


@pytest.mark.parametrize(
    "call, position, source_type",
    [
        ("bitCount(fin[i])", 1, "float"),
        ("bitCount(outp[i])", 1, "vec3"),
        ("bitfieldReverse(i > 0u)", 1, "bool"),
        ("bitfieldReverse(mat2(1.0))", 1, "mat2"),
        ("bitCount(sin(outp[i]))", 1, "vec3"),
        ("findLSB(isnan(outp[i]))", 1, "bvec3"),
        ("bitfieldReverse(sin(outp[i]) + outp[i])", 1, "vec3"),
        ("bitfieldInsert(i, intBitsToFloat(ivec3(5)), 1, 2)", 2, "vec3"),
        ("bitfieldExtract(i, abs(outp[i]), 2)", 2, "vec3"),
        ("bitfieldInsert(i, i, 3, equal(outp[i], vec3(1.0)))", 4, "bvec3"),
        ("findLSB(1.5)", 1, "float"),
        ("findMSB(outp[i].yx)", 1, "vec2"),
        ("bitfieldExtract(fin[i], 3, 5)", 1, "float"),
        ("bitfieldExtract(i, 1.25, 5)", 2, "float"),
        ("bitfieldExtract(i, 3, true)", 3, "bool"),
        ("bitfieldInsert(true, i, 3, 5)", 1, "bool"),
        ("bitfieldInsert(i, outp[i], 3, 5)", 2, "vec3"),
        ("bitfieldInsert(i, i, 1.5, 5)", 3, "float"),
        ("bitfieldInsert(i, i, 3, fin[i])", 4, "float"),
    ],
)
def test_bit_operations_require_integer_arguments(
    tmp_path, monkeypatch, call, position, source_type
):
    from crosstl import _crosstl

    def unexpected(*args, **kwargs):
        pytest.fail("invalid bit operation reached a target generator")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unexpected)
    source = program(call + ";")
    path = tmp_path / "bits.cgl"
    path.write_text(source)
    name = call.partition("(")[0]
    for target in (None, *crosstl.supported_backends()):
        with pytest.raises(TranslationDiagnostic) as error:
            if target is None:
                crosstl.check(source)
            else:
                crosstl.translate(path, target)
        diagnostic = error.value
        assert diagnostic.target == (target or "cgl")
        if target == "metal" and name in {"findLSB", "findMSB"}:
            assert (
                diagnostic.project_diagnostic_code
                == "project.translate.metal-lowering-unsupported"
            )
            assert f"{name}: the operand" in str(diagnostic)
            continue
        assert (
            diagnostic.project_diagnostic_code
            == "project.translate.crossgl-invalid-argument"
        )
        assert diagnostic.function_name == name
        assert diagnostic.argument_position == position
        assert diagnostic.source_type == source_type
        assert "integer" in str(diagnostic)


def test_explicit_integer_conversions_and_user_defined_overloads():
    crosstl.check(
        program(
            "uint x = bitfieldInsert(i, uint(fin[i]), int(fin[i]), int(true));"
            "ivec2 y = bitfieldExtract(ivec2(outp[i].yx), i, 2);"
            "int n = bitCount(fin[i]) + findLSB(y.x);",
            "int bitCount(float value, int add = 0) { return int(value) + add; }",
        )
    )
