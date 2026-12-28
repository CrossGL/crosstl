"""Rust unary atomics preserve both the original value and the updated cell."""

from dataclasses import replace

import pytest

from tools.coverage import execution, probes, runner
from tools.coverage.features import rust
from tools.coverage.model import Param, Result, Signature, Type

_WORD = Type("uint")


def _atomic(operation):
    spelling = (
        f"unsafe {operation}::<_, "
        "{ Scope::Subgroup as u32 }, { Semantics::NONE.bits() }>"
    )
    return rust._feature(
        operation,
        "arch",
        Signature(_WORD, (Param(_WORD, "inout"),)),
        spelling,
        "",
        "compute",
        frozenset(),
    )


@pytest.mark.parametrize(
    "operation,expression",
    [
        ("atomic_i_decrement", "atomicAdd(outp[i * 2u], 4294967295u)"),
        ("atomic_i_increment", "atomicAdd(outp[i * 2u], 1u)"),
        ("atomic_load", "atomic_load(outp[i * 2u])"),
    ],
)
def test_unary_atomic_uses_two_disjoint_words_per_invocation(operation, expression):
    feature = _atomic(operation)
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    assert (
        native.reads
        == crossgl.reads
        == ("uint", f"-> atomic {_WORD!r}", f"-> {_WORD!r}")
    )
    assert "outp[i * 2] = uin[i + 0];" in native.source
    assert f"let old: u32 = unsafe {{ {operation}::<" in native.source
    assert "(&mut outp[i * 2])" in native.source
    assert "outp[i * 2 + 1] = old;" in native.source
    assert "outp[i * 2u] = uin[i + 0u];" in crossgl.source
    assert f"uint old = {expression};" in crossgl.source
    assert "outp[i * 2u + 1] = old;" in crossgl.source
    for probe in (native, crossgl):
        baseline = probes.build(feature, probe.language, baseline=True)
        assert baseline.reads == probe.reads
        assert "atomic" not in baseline.source
        assert " = outp[i * 2" in baseline.source
        assert " = old;" in baseline.source

    imported = runner.translate(native.source, ".rs", "cgl", "rust")
    for direction, source in (("input", imported), ("output", crossgl.source)):
        translated = runner.translate(source, ".cgl", "rust", "cgl")
        result = Result(
            feature, direction, "supported", sources=(native.source, translated)
        )
        assert execution.executable(result)
        expected = "atomic_load" if operation == "atomic_load" else "atomic_i_add"
        assert f"::{expected}::<" in translated
        assert " = old;" in translated


def test_unary_atomic_layout_is_specific_to_a_mutable_uint():
    original = _atomic("atomic_load")
    ordinary = replace(original, signature=Signature(_WORD, (Param(_WORD),)))
    probe = probes.build(ordinary, "rust")
    assert "outp[i * 2" not in probe.source
    assert "uin[i + 0]" in probe.source
