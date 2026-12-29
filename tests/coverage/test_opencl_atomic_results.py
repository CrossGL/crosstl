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


def _c11(name, spelling):
    values = () if "load" in name else (Param(WORD),)
    order = (
        (Param(Type("uint", opaque="memory_order"), "const"),)
        if name.endswith("_explicit")
        else ()
    )
    slot = Param(Type("int", opaque="atomic_int"), "inout")
    return Feature(
        "opencl",
        "function",
        name,
        Signature(WORD, (slot, *values, *order)),
        group="c11-atomic",
        crossgl=spelling,
        counterpart=Signature(WORD, (Param(WORD, "inout"), *values)),
    )


C11 = [
    _c11("atomic_fetch_add", "opencl_atomic_fetch_add"),
    _c11("atomic_exchange_explicit", "atomicExchange"),
    _c11("atomic_load", "opencl_atomic_load"),
    _c11("atomic_load_explicit", "atomicLoad"),
]


def _row(feature):
    source = probes.build(feature, "opencl").source
    return Result(feature, "input", "supported", sources=(source, source))


@pytest.mark.parametrize("feature", LEGACY + C11)
def test_atomic_returns_use_the_same_index_in_both_probes_and_baselines(feature):
    assert opencl_atomics.returns_word(feature)
    for language in ("opencl", "crossgl"):
        probe = probes.build(feature, language)
        base = probes.build(feature, language, baseline=True)
        store = f"{SLOT} = original;"
        if feature.name.endswith("_explicit"):
            store = (
                f"atomic_store_explicit(&{SLOT}, original, memory_order_relaxed);"
                if language == "opencl"
                else f"atomicStore({SLOT}, original);"
            )
        elif feature.group == "c11-atomic":
            store = (
                f"atomic_store(&{SLOT}, original);"
                if language == "opencl"
                else f"opencl_atomic_store({SLOT}, original);"
            )
        assert store in probe.source
        assert store in base.source
        assert "int original = 0;" in base.source
        assert "int original = 0;" not in probe.source
        assert probe.reads == base.reads
    row = _row(feature)
    assert host.accepts(row)
    for change in (
        {"signature": Signature(Type("uint"), feature.signature.params)},
        {"category": "method"},
        {"group": "other"},
        {"stage": "fragment"},
        {"counterpart": feature.signature},
        {"crossgl": "atomicMax"},
        {"name": "atom_cmpxchg"},
    ):
        alternate = replace(feature, **change)
        assert not opencl_atomics.returns_word(alternate)
        assert not host.accepts(replace(row, feature=alternate))


@pytest.mark.parametrize("feature", [LEGACY[0], C11[0], C11[-1]])
def test_only_the_separate_invocation_slot_can_hold_the_returned_word(feature):
    row = _row(feature)
    source = row.sources[0]
    store = next(line for line in source.splitlines(keepends=True) if SLOT in line)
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
        source.replace(store, store.replace("original", "helper(original)")),
    ):
        assert source != unsafe
        assert not host.accepts(replace(row, sources=(unsafe, source)))
        assert not host.accepts(replace(row, sources=(source, unsafe)))


@pytest.mark.parametrize("feature", C11)
def test_signed_c11_calls_keep_their_order_and_storage(feature):
    native = probes.build(feature, "opencl")
    crossgl = probes.build(feature, "crossgl")
    assert opencl_atomics.same_storage(feature, native.reads, crossgl.reads)
    assert not opencl_atomics.same_storage(
        feature, ("int", *native.reads), crossgl.reads
    )
    assert not opencl_atomics.same_storage(
        feature, native.reads, (*crossgl.reads, "int")
    )
    assert (len(native.reads) == 1) == ("load" in feature.name)
    original = next(
        line for line in native.source.splitlines() if "int original =" in line
    )
    assert f"{feature.name}(&outp[i]" in original
    explicit = feature.name.endswith("_explicit")
    assert ("memory_order_relaxed" in original) == explicit
    assert f"int original = {feature.crossgl}(" in crossgl.source
    other = (
        "opencl_" + feature.name.removesuffix("_explicit") if explicit else "atomicLoad"
    )
    assert not opencl_atomics.returns_word(replace(feature, crossgl=other))
    assert not opencl_atomics.returns_word(replace(feature, counterpart=None))
    row = _row(feature)
    wrong_order = native.source.replace("memory_order_relaxed", "memory_order_release")
    if not explicit:
        wrong_order = native.source.replace(
            "atomic_store(", "atomic_store_explicit("
        ).replace(", original);", ", original, memory_order_relaxed);")
    assert wrong_order != native.source
    assert not host.accepts(replace(row, sources=(native.source, wrong_order)))
    dropped = native.source.replace("int original = ", "")
    dropped = "".join(
        line for line in dropped.splitlines(keepends=True) if SLOT not in line
    )
    assert not host.accepts(replace(row, sources=(dropped, dropped)))
    if "load" in feature.name:
        assert not host.accepts(
            replace(
                row,
                feature=replace(feature, signature=None),
                sources=(dropped, dropped),
            )
        )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires Clang and PoCL"
)
def test_pocl_checks_the_result_before_comparing_the_translation():
    def overwrite(source):
        return source.replace(" = original;", " = 0;").replace(", original", ", 0")

    cases = []
    for feature in LEGACY + C11:
        for translate in (runner.run_input, runner.run_output):
            row = translate(feature, "opencl")
            native, translated = row.sources
            bad_reference = overwrite(native)
            changed = overwrite(translated)
            dropped = "".join(
                line
                for line in translated.splitlines(keepends=True)
                if f"{execution.THREADS}u" not in line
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
