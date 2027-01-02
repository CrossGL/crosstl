"""CrossGL checks bit operations before any target-specific lowering."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.refusals import WGSLRefusal

from .test_crossgl_check import program


@pytest.mark.parametrize(
    "name, arity",
    [
        ("bitCount", 1),
        ("bitfieldReverse", 1),
        ("findLSB", 1),
        ("findMSB", 1),
        ("countbits", 1),
        ("reversebits", 1),
        ("firstbithigh", 1),
        ("firstbitlow", 1),
        ("popcount", 1),
        ("clz", 1),
        ("ctz", 1),
        ("bitfieldExtract", 3),
        ("bitfieldInsert", 4),
    ],
)
@pytest.mark.parametrize("delta", [-1, 1])
def test_bit_argument_count(tmp_path, monkeypatch, name, arity, delta):
    from crosstl import _crosstl

    def unexpected(*args, **kwargs):
        pytest.fail("invalid bit function call reached a target generator")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unexpected)
    count = arity + delta
    arguments = ["i"] * arity if arity == 1 else ["i"] * (arity - 2) + ["0", "4"]

    def source(args):
        return program(f"uint bits = uint({name}({', '.join(args)}));")

    crosstl.check(source(arguments))
    bad = source((arguments + ["1"])[:count])
    path = tmp_path / "bits.cgl"
    path.write_text(bad)
    for target in [None, *crosstl.supported_backends()]:
        if target == "wgsl" and name in {
            "bitCount",
            "findLSB",
            "findMSB",
            "bitfieldExtract",
            "bitfieldInsert",
        }:
            with pytest.raises(
                WGSLRefusal, match=rf"exactly {arity} arguments?; got {count}"
            ):
                crosstl.translate(path, target)
            continue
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


def test_bit_function_overload_and_default():
    helper = "uint countbits(uint x, uint a, uint b = 2u) { return x + a + b; }"
    crosstl.check(
        program(
            "uint x = countbits(i) + countbits(i, 7u) + countbits(i, 1u, 4u);",
            helper,
        )
    )
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(program("uint x = countbits();", helper))
    assert error.value.accepted_counts == (1, 2, 3)
