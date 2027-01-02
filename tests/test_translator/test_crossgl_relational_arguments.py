"""CrossGL vector comparisons and boolean reductions have fixed argument counts."""

import pytest

import crosstl
from crosstl import _crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

from .test_crossgl_check import program


@pytest.mark.parametrize(
    "name, arity",
    [
        ("any", 1),
        ("all", 1),
        ("not", 1),
        ("equal", 2),
        ("notEqual", 2),
        ("lessThan", 2),
        ("lessThanEqual", 2),
        ("greaterThan", 2),
        ("greaterThanEqual", 2),
    ],
)
def test_relational_arguments_before_codegen(monkeypatch, tmp_path, name, arity):
    def unused(*args, **kwargs):
        pytest.fail("malformed relational call reached the target generator")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unused)

    def source(count):
        operand = "bvec3(true)" if arity == 1 else "outp[i]"
        expr = f"{name}({', '.join([operand] * count)})"
        if name not in {"any", "all"}:
            expr = f"any({expr})"
        return program(f"bool result = {expr};")

    crosstl.check(source(arity))
    path = tmp_path / "relation.cgl"
    for count in range(arity + 2):
        if count == arity:
            continue
        bad = source(count)
        path.write_text(bad)
        for target in [None, *crosstl.supported_backends()]:
            with pytest.raises(TranslationDiagnostic) as error:
                if target is None:
                    crosstl.check(bad)
                else:
                    crosstl.translate(path, target)
            diagnostic = error.value
            assert (
                diagnostic.project_diagnostic_code
                == "project.translate.crossgl-argument-count"
            )
            assert diagnostic.function_name == name
            assert diagnostic.argument_count == count
            assert diagnostic.accepted_counts == (arity,)
            assert diagnostic.target == (target or "cgl")


def test_relational_overload_with_default():
    helper = "bool any(uint x, uint y, uint z = 0u) { return x + y > z; }"
    crosstl.check(
        program("bool b = any(bvec2(true)) && any(i, i) && any(i, i, i);", helper)
    )
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(program("bool b = any();", helper))
    assert error.value.accepted_counts == (1, 2, 3)
