"""Run deterministic storage, counter and shared atomic updates in the OpenGL ES driver."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    gles_atomics,
    gles_compute,
    gles_counters,
    probes,
    runner,
)
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _row(name="atomicAdd"):
    word = Type("uint")
    if name in gles_atomics.SHARED:
        feature = Feature("gles", "compute", name, None)
    else:
        if name in gles_counters.PROBES:
            params = (Param(Type("", opaque="atomic_uint")),)
        else:
            inputs = 2 if name == "atomicCompSwap" else 1
            params = (Param(word, "inout"),) + (Param(word),) * inputs
        feature = Feature(
            "gles",
            "function",
            name,
            Signature(word, params),
            crossgl=name,
            group="atomic-memory-functions" if name in gles_atomics.OPERATIONS else "",
        )
    native = probes.build(feature, "gles").source
    return Result(feature, "output", "supported", sources=(native, native))


def _run(cases):
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    results, used = execution.run(cases, gles_compute.RUNTIME, workers=1)
    assert used == [gles_compute.RUNTIME]
    return results


def test_only_known_unsigned_operations_in_private_slots_are_dispatched():
    case = _row()
    assert execution.executable(case)
    for change in (
        {"group": "other"},
        {"category": "operator"},
        {"stage": "fragment"},
        {"counterpart": case.feature.signature},
        {"signature": None},
    ):
        assert not execution.executable(
            replace(case, feature=replace(case.feature, **change))
        )
    source = case.sources[0]
    for before, after in (
        ("binding = 0", "binding = 1"),
        ("local_size_x = 1", "local_size_x = 2"),
        ("uint uin", "int uin"),
        ("uint outp", "int outp"),
        ("outp[i]", "outp[0]"),
        ("outp[i]", "outp[i + 1u]"),
        ("outp[i + 64u]", "outp[i + 1u]"),
        ("outp[i + 64u]", "outp[i + 128u]"),
        ("outp[i + 64u] = ~original;", ""),
        ("outp[i]", "uin[i]"),
        ("i + 0u", "i + 80u"),
        ("atomicAdd", "atomicMin"),
        ("atomicAdd(outp[i], a1);", ""),
        ("atomicAdd(", "barrier(); atomicAdd("),
        ("void main", "shared int cell; void main"),
        ("void main", "buffer Spare {uint other[];}; void main"),
        ("void main", "#define atomicAdd atomicOr\nvoid main"),
    ):
        bad = source.replace(before, after)
        assert bad != source
        assert not execution.executable(replace(case, sources=(bad, bad)))


def test_unsigned_wraparound_ordering_and_conditional_updates():
    high = 0xFFFFFFFF
    old = np.array([high, 1, 2], np.uint32)
    data = np.array([high, high, 2, 3], np.uint32)
    for name, expected in (
        ("atomicAdd", [high - 1, 0, 4]),
        ("atomicMin", [high, 1, 2]),
        ("atomicMax", [high, high, 2]),
        ("atomicCompSwap", [high, 1, 3]),
    ):
        result = gles_atomics.expected(name, data, old)
        assert result.dtype == np.uint32
        assert result.tolist() == expected


def test_all_storage_atomics_require_the_return_and_a_verified_reference():
    cases = []
    for name in sorted(gles_atomics.OPERATIONS):
        row = _row(name)
        native = row.sources[0]
        store = f"outp[i + {execution.THREADS}u] = ~original;"
        assert store in native
        inverted = native.replace("~original", "original")
        missing = native.replace(store, "")
        unsafe = native.replace(store, "outp[i + 1u] = ~original;")
        cases.extend(
            replace(row, sources=pair)
            for pair in (
                (native, inverted),
                (native, missing),
                (inverted, inverted),
                (native, unsafe),
            )
        )
    results = _run(cases)
    for i in range(0, len(results), 4):
        inverted, missing, reference, unsafe = results[i : i + 4]
        for wrong in (inverted, missing):
            assert wrong.runtime == gles_compute.RUNTIME and wrong.outcome == "wrong"
            assert execution.DIVERGED in wrong.detail
        assert not reference.runtime and "native atomic return" in reference.unrun
        assert not unsafe.runtime and "different dispatch" in unsafe.unrun


def test_generated_atomic_updates_in_both_directions():
    cases = []
    for name in sorted(
        gles_atomics.OPERATIONS | set(gles_atomics.SHARED) | set(gles_counters.PROBES)
    ):
        case = _row(name)
        native = probes.build(case.feature, "gles")
        crossgl = probes.build(case.feature, "crossgl")
        imported = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["gles"]
        )
        for direction, program in (("input", imported), ("output", crossgl.source)):
            emitted = runner.translate(program, ".cgl", "gles", "cgl")
            cases.append(
                replace(case, direction=direction, sources=(native.source, emitted))
            )
    for result in _run(cases):
        assert (
            result.runtime == gles_compute.RUNTIME and result.outcome == "supported"
        ), result


def test_invalid_reference_cannot_confirm_a_translation_and_dropped_updates_diverge():
    case = _row("atomicCompSwap")
    native = case.sources[0]
    swapped = native.replace(", a1, a2);", ", a2, a1);")
    missing = native.replace(
        "uint original = atomicCompSwap(outp[i], a1, a2);", ""
    ).replace("outp[i + 64u] = ~original;", "")
    shifted = native.replace("i + 0u", "i + 1u")
    results = _run(
        [
            replace(case, sources=(native, swapped)),
            replace(case, sources=(native, missing)),
            replace(case, sources=(shifted, shifted)),
        ]
    )
    first, second, invalid = results
    for wrong in (first, second):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
    assert not invalid.runtime and "native atomic update" in invalid.unrun


@pytest.mark.parametrize("name", ["atomic-add", "atomicCounterIncrement"])
def test_counter_and_shared_templates_reject_unsafe_or_unrelated_programs(name):
    row = _row(name)
    native = row.sources[0]
    assert execution.executable(row)
    for before, after in (
        ("local_size_x = 1", "local_size_x = 1 + 1"),
        ("void main", "shared int other; void main"),
        ("void main", "#define EXTRA 1\nvoid main"),
        ("uint i =", "barrier(); uint i ="),
        ("uint i =", "memoryBarrierAtomicCounter(); uint i ="),
        ("uint i =", "atomicCounter(other); uint i ="),
        (
            ("shared int cell;", "int cell;")
            if name == "atomic-add"
            else ("layout(binding = 0) uniform highp atomic_uint u0;", "")
        ),
        (
            ("atomicAdd(cell, 5)", "atomicMin(cell, 5)")
            if name == "atomic-add"
            else ("atomicCounterIncrement(u0)", "atomicCounter(u0)")
        ),
        (
            ("int iin", "uint iin")
            if name == "atomic-add"
            else ("uint outp", "float outp")
        ),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, bad))
        )


def test_counter_requires_the_active_es_context():
    pytest.importorskip("moderngl")
    row = _row("atomicCounter")
    result = gles_compute.compare(row.sources, ["fin"], row.feature.name)
    assert "missing ES counter context" in result["unrun"]


def test_counter_return_and_final_word_are_checked_even_on_wraparound():
    inc = _row("atomicCounterIncrement")
    dec = _row("atomicCounterDecrement")
    a, b = inc.sources[0], dec.sources[0]
    # Reading alone returns the same value as increment. Only the counter differs.
    read = a.replace("atomicCounterIncrement", "atomicCounter")
    wrap = b.replace(" = r;", " = r == 0xffffffffu ? 0u : r;")
    moved = b.replace("binding = 0) uniform", "binding = 0, offset = 4) uniform")
    guard = a.replace(" = r;", " = r; outp[1] = r;")
    update, returned, offset, overrun, invalid = _run(
        [
            replace(inc, sources=(a, read)),
            replace(dec, sources=(b, wrap)),
            replace(dec, sources=(b, moved)),
            replace(inc, sources=(a, guard)),
            replace(dec, sources=(wrap, wrap)),
        ]
    )
    for wrong in (update, returned):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
    assert offset.outcome == "wrong" and execution.REBOUND in offset.detail
    assert overrun.outcome == "wrong" and "outside" in overrun.detail
    assert not invalid.runtime and "native counter probe" in invalid.unrun


def test_shared_atomic_compare_exchange_checks_success_and_failure():
    row = _row("atomic-compare-exchange")
    native = row.sources[0]
    success = native.replace("cell, 3, 20", "cell, 3, 3")
    failure = native.replace(" + cell", " + 20")
    first, second, invalid = _run(
        [
            replace(row, sources=(native, success)),
            replace(row, sources=(native, failure)),
            replace(row, sources=(failure, failure)),
        ]
    )
    for wrong in (first, second):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
    assert not invalid.runtime and "native shared atomic" in invalid.unrun
