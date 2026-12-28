"""Rust Float constants must survive both translation paths with a live storage input."""

from dataclasses import replace

import pytest

from tools.coverage import execution, probes, runner
from tools.coverage.features import rust
from tools.coverage.model import Param, Result, Signature, Type

_CONSTANTS = (
    "epsilon",
    "infinity",
    "max_value",
    "min_positive_value",
    "min_value",
    "nan",
    "neg_infinity",
    "neg_zero",
)


def _constant(method):
    return rust._feature(
        f"Float::{method}",
        "float",
        Signature(Type("float"), ()),
        f"f32::{method}",
        "",
        "compute",
        frozenset(),
    )


@pytest.mark.parametrize("method", _CONSTANTS)
def test_float_constants_keep_the_input_and_return_all_bits(method):
    feature = _constant(method)
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    assert native.reads == crossgl.reads == ("float", f"-> {Type('uint')!r}")
    assert f"let r: f32 = f32::{method}();" in native.source
    assert "outp: &mut [u32]" in native.source
    assert "outp[i] = r.to_bits() ^ fin[i + 0].to_bits();" in native.source
    assert (
        "outp[i] = floatBitsToUint(r) ^ floatBitsToUint(fin[i + 0u]);" in crossgl.source
    )
    for probe in (native, crossgl):
        baseline = probes.build(feature, probe.language, baseline=True)
        assert baseline.reads == probe.reads
        # Only the constant changes. Neither the XOR nor the bit casts should
        # become the semantic ID of a method that lowers to a literal.
        declaration = next(
            line
            for line in probe.source.splitlines()
            if line.strip().startswith(("let r:", "float r ="))
        )
        expected = declaration.partition(" = ")[0] + " = 1.0;"
        assert baseline.source == probe.source.replace(declaration, expected)

    imported = runner.translate(native.source, ".rs", "cgl", "rust")
    for direction, source in (("input", imported), ("output", crossgl.source)):
        translated = runner.translate(source, ".cgl", "rust", "cgl")
        result = Result(
            feature, direction, "supported", sources=(native.source, translated)
        )
        assert execution.executable(result)
        assert translated.count(".to_bits()") == 2
        assert "^" in translated
        assert not execution.executable(
            replace(
                result, sources=(native.source, translated.replace("fin", "unused"))
            )
        )


def test_only_nullary_float_methods_read_the_mask():
    constant = _constant("epsilon")
    ordinary = replace(constant, language="glsl", name="epsilon", spelling="epsilon")
    assert "^" not in probes.build(ordinary, "glsl").source
    assert "^" not in probes.build(ordinary, "crossgl").source
    unary = replace(
        constant,
        name="Float::sin",
        signature=Signature(Type("float"), (Param(Type("float")),)),
        spelling=".sin",
        crossgl="sin",
    )
    assert "^" not in probes.build(unary, "rust").source
    assert "^" not in probes.build(unary, "crossgl").source
