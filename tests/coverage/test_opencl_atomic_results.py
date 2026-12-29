"""The returned word and the effect of a signed OpenCL atomic are both observable."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, opencl_atomics
from tools.coverage import opencl_compute as host
from tools.coverage import probes, runner
from tools.coverage.model import Feature, Param, Result, Signature, Type

WORD = Type("int")
SLOT = f"outp[i + {execution.THREADS}u]"
LEGACY = [
    Feature(
        "opencl",
        "function",
        name,
        Signature(WORD, (Param(WORD, "inout"), *args)),
        group="atomic",
        crossgl=spelling,
    )
    for name, spelling, args in (
        ("atom_add", "atomicAdd", (Param(WORD),)),
        ("atomic_dec", "atomicSub({0}, 1)", ()),
    )
]


def _row(feature):
    source = probes.build(feature, "opencl").source
    return Result(feature, "input", "supported", sources=(source, source))


@pytest.mark.parametrize("feature", LEGACY)
def test_atomic_returns_use_the_same_index_in_both_probes_and_baselines(feature):
    assert opencl_atomics.returns_word(feature)
    for language in ("opencl", "crossgl"):
        probe = probes.build(feature, language)
        base = probes.build(feature, language, baseline=True)
        assert f"{SLOT} = original;" in probe.source
        assert f"{SLOT} = original;" in base.source
        assert "int original = 0;" in base.source
        assert "int original = 0;" not in probe.source
        assert probe.reads == base.reads
    row = _row(feature)
    assert host.accepts(row)
    for change in (
        {"signature": Signature(Type("uint"), feature.signature.params)},
        {"category": "method"},
        {"group": "c11-atomic"},
        {"stage": "fragment"},
        {"counterpart": feature.signature},
        {"crossgl": "atomicMax"},
        {"name": "atom_cmpxchg"},
    ):
        alternate = replace(feature, **change)
        assert not opencl_atomics.returns_word(alternate)
        assert not host.accepts(replace(row, feature=alternate))


def test_only_the_separate_invocation_slot_can_hold_the_returned_word():
    row = _row(LEGACY[0])
    source = row.sources[0]
    store = f"    {SLOT} = original;\n"
    dropped = source.replace(store, "")
    assert not host.accepts(replace(row, sources=(dropped, source)))
    assert host.accepts(replace(row, sources=(source, dropped)))
    for unsafe in (
        source.replace(SLOT, "outp[i]"),
        source.replace(SLOT, "outp[0]"),
        source.replace(SLOT, "outp[i + 1u]"),
        source.replace(SLOT, f"outp[i + {execution.THREADS + 1}u]"),
        source.replace(store, store + store),
        source.replace(store, "    ++i;\n" + store),
        source.replace(" = original;", " = helper(original);"),
    ):
        assert source != unsafe
        assert not host.accepts(replace(row, sources=(unsafe, source)))
        assert not host.accepts(replace(row, sources=(source, unsafe)))


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires Clang and PoCL"
)
def test_pocl_checks_the_result_before_comparing_the_translation():
    cases = []
    for feature in LEGACY:
        for translate in (runner.run_input, runner.run_output):
            row = translate(feature, "opencl")
            native, translated = row.sources
            bad_reference = native.replace(" = original;", " = 0;")
            changed = translated.replace(" = original;", " = 0;")
            dropped = "".join(
                line
                for line in translated.splitlines(keepends=True)
                if " = original;" not in line
            )
            assert (
                bad_reference != native
                and changed != translated
                and dropped != translated
            )
            cases.extend(
                (
                    row,
                    replace(row, sources=(native, changed)),
                    replace(row, sources=(native, dropped)),
                    replace(row, sources=(bad_reference, changed)),
                )
            )
    assert all(map(execution.executable, cases))
    checked, used = execution.run(cases, runtimes=host.RUNTIME, workers=1)
    assert used == [host.RUNTIME] and len(checked) == len(cases)
    for i in range(0, len(checked), 4):
        good, changed, dropped, bad_reference = checked[i : i + 4]
        assert good.runtime == host.RUNTIME and good.outcome == "supported"
        for failure in (changed, dropped):
            assert failure.outcome == "wrong" and failure.runtime == host.RUNTIME
            assert f"word {execution.THREADS}," in failure.detail
        assert (
            not bad_reference.runtime and "native atomic update" in bad_reference.unrun
        )
        assert "returned word for work-item 0" in bad_reference.unrun
