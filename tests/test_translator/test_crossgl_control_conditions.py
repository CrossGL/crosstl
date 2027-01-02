"""Branch and loop tests select one path, unlike a component-wise conditional."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

from .test_crossgl_check import program


@pytest.mark.parametrize(
    "statement",
    [
        "if (COND) { outp[i] = vec3(1.0); }",
        "for (int j = 0; COND; j++) { break; }",
        "while (COND) { break; }",
        "do { i++; } while (COND);",
    ],
)
@pytest.mark.parametrize(
    "condition, spelling",
    [
        ("bvec2(true, false)", "bvec2"),
        ("outp[i]", "vec3"),
        ("matrixValue()", "mat2"),
        ("flag", "bvec3"),
    ],
)
def test_branch_and_loop_conditions_require_a_scalar(
    statement, condition, spelling, monkeypatch, tmp_path
):
    from crosstl import _crosstl

    def unused(*args, **kwargs):
        pytest.fail("a non-scalar control condition reached code generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unused)
    source = program(
        "bvec3 flag = bvec3(true); " + statement.replace("COND", condition),
        "mat2 matrixValue() { return mat2(1.0); }",
    )
    path = tmp_path / "condition.cgl"
    path.write_text(source, encoding="utf-8")
    for target in (None, *crosstl.supported_backends()):
        with pytest.raises(TranslationDiagnostic) as exc:
            if target is None:
                crosstl.check(source)
            else:
                crosstl.translate(path, backend=target, format_output=False)
        error = exc.value
        assert (
            error.project_diagnostic_code
            == "project.translate.crossgl-invalid-conversion"
        )
        assert error.source_type == spelling
        assert error.target_type == "bool"
        assert "condition" in str(error)


@pytest.mark.parametrize(
    "body",
    [
        "if (any(bvec2(true, false))) { outp[i] = vec3(1.0); }",
        "if (flag.x) { outp[i] = vec3(1.0); }",
        "if (i == 0u) { bvec3 flag = bvec3(true); if (all(flag)) { i++; } }",
        "for (bool flag = false; flag; flag = false) { break; }",
        "for (;;) { break; }",
        "while (fin[i] > 0.0) { break; }",
        "do { i++; } while (false);",
        "outp[i] = flag ? vec3(1.0) : vec3(2.0);",
    ],
)
def test_scalar_conditions_and_vector_selections_remain_valid(body):
    assert crosstl.check(program("bvec3 flag = bvec3(true); " + body)) is None
