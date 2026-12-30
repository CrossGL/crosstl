"""Both the word returned by an OpenCL atomic and the updated slot must survive."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import (
    execution,
    gles_from_opencl,
    gles_opencl_atomics,
    opencl_atomics,
    opencl_es_unsigned,
    opencl_from_gles,
    pairs,
    probes,
    validators,
)
from tools.coverage.model import DirectCompute, Feature, Param, Result, Signature, Type


def _members(name, op):
    word, unsigned = Type("int"), Type("uint")
    plain = Signature(word, (Param(word, "inout"), Param(word)))
    explicit = name.endswith("_explicit")
    c11 = Signature(
        word,
        (
            Param(Type("int", opaque="atomic_int"), "inout"),
            Param(word),
            Param(Type("uint", opaque="memory_order"), "const"),
        ),
    )
    return (
        Feature(
            "opencl",
            "function",
            name,
            c11 if explicit else plain,
            group="c11-atomic" if explicit else "atomic",
            crossgl=op,
            counterpart=plain if explicit else None,
        ),
        Feature(
            "gles",
            "function",
            op,
            Signature(unsigned, (Param(unsigned, "inout"), Param(unsigned))),
            group="atomic-memory-functions",
            crossgl=op,
        ),
    )


@pytest.mark.parametrize("name,op", sorted(gles_opencl_atomics.OPERATIONS.items()))
def test_signed_slots_are_disjoint_and_all_lanes_are_observable(name, op):
    f, peer = _members(name, op)
    assert gles_from_opencl.matches(f, peer)
    source = probes.build(f, "opencl").source
    row = Result(f, "pair", "supported", into="gles", sources=(source, "shader"))
    assert execution.executable(row)
    for before, after in (
        ("i + 64u", "i + 63u"),
        ("i + 0u", "i + 1u"),
        ("int* outp", "uint* outp"),
        ("int original", "++i; int original"),
    ):
        assert before in source
        alternate = replace(row, sources=(source.replace(before, after), "shader"))
        assert not execution.executable(alternate)
    operand, old, expected = gles_opencl_atomics.samples(name)
    n = execution.THREADS
    assert len(set(expected)) == 2 * n and execution._UNWRITTEN not in expected
    assert expected[n:].tolist() == old.tolist()
    assert (
        expected[0]
        == {"atomicAnd": 1, "atomicOr": 7, "atomicXor": 6, "atomicExchange": 3}[op]
    )
    assert old[0] == 5 and operand[0] == 3
    assert old[1] == 0x80000105 and operand[2] < 0
    assert gles_from_opencl._expected(f, expected.tolist())
    for index in (0, n - 1, n, 2 * n - 1):
        broken = expected.tolist()
        broken[index] ^= 1
        assert not gles_from_opencl._expected(f, broken)
    assert not gles_from_opencl._complete({"words": expected[:n].tolist()}, name)


def test_unknown_overloads_and_unbounded_access_stay_ineligible():
    feature, partner = _members("atomic_exchange_explicit", "atomicExchange")
    assert len(gles_opencl_atomics.OPERATIONS) == 12
    for change in (
        dict(name="atomic_exchange"),
        dict(name="atomic_store_explicit"),
        dict(group="other"),
        dict(signature=None),
        dict(target="vulkan"),
        dict(stage="fragment"),
    ):
        assert not gles_from_opencl.matches(replace(feature, **change), partner)
        assert not gles_from_opencl.matches(feature, replace(partner, **change))
    for unexpected in (
        "atomicAdd(outp[i], a1)",
        "atomicXor(iin[i], a1)",
        "atomicCounter(buf)",
    ):
        assert gles_opencl_atomics.remaining(unexpected) == unexpected
    for expression in (
        "outp[0]",
        "outp[(i + 63u)]",
        "outp[(i + 65u)]",
        "iin[i] = 0",
        "i++",
        "alias(outp)",
    ):
        assert not gles_opencl_atomics.bounded(expression)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PoCL and llvmpipe",
)
def test_es_atomic_updates_and_returned_values_are_checked_independently():
    rows = []
    for name, op in (
        ("atom_and", "atomicAnd"),
        ("atomic_or", "atomicOr"),
        ("atomic_fetch_xor_explicit", "atomicXor"),
        ("atomic_exchange_explicit", "atomicExchange"),
    ):
        feature, partner = _members(name, op)
        row = pairs.run_pair(feature, "opencl", "gles", partner)
        assert execution.executable(row), row
        source, target = row.sources
        assert validators.validate("opencl", source, "compute", "probe").accepted
        update = f"{op}(outp[i], a1)"
        store = next(line for line in target.splitlines() if "i + 64u" in line)
        assert update in target and "original" in store
        wrong_reference = source.replace("= original;", "= 0;").replace(
            ", original,", ", 0,"
        )
        assert wrong_reference != source
        rows.extend(
            (
                row,
                replace(row, sources=(source, target.replace(update, "outp[i]"))),
                replace(
                    row,
                    sources=(
                        source,
                        target.replace(store, store.replace("original", "outp[i]")),
                    ),
                ),
                replace(
                    row,
                    sources=(
                        source,
                        target.replace(
                            store, "if (gl_GlobalInvocationID.x != 63u) " + store
                        ),
                    ),
                ),
                replace(row, sources=(wrong_reference, target)),
                replace(row, sources=(source, target.replace("i + 64u", "i + 63u"))),
            )
        )
    checked, devices = execution.run(rows, gles_from_opencl.RUNTIME)
    assert set(devices) == set(gles_from_opencl.DEVICES)
    for i in range(0, len(rows), 6):
        good, missing, updated, tail, reference, unsafe = checked[i : i + 6]
        assert (
            good.runtime == gles_from_opencl.RUNTIME and good.outcome == "supported"
        ), good
        for failure, word in ((missing, 0), (updated, 64), (tail, 127)):
            assert (
                failure.outcome == "wrong" and f"Word {word}:" in failure.detail
            ), failure
        assert not reference.runtime and "native probe diverged" in reference.unrun
        assert not unsafe.runtime and "indexing" in unsafe.unrun


_UNSIGNED = {
    "atom_and": "atomicAnd",
    "atom_or": "atomicOr",
    "atom_xor": "atomicXor",
    "atom_xchg": "atomicExchange",
}


@pytest.mark.parametrize("name,operation", _UNSIGNED.items())
def test_unsigned_es_references_check_both_regions_and_untouched_words(name, operation):
    partner, es = _members(name, operation)
    assert opencl_from_gles.matches(es, partner)
    assert not opencl_from_gles.matches(
        replace(es, signature=partner.signature), partner
    )
    source = probes.build(es, "gles").source
    row = Result(
        es,
        "pair",
        "supported",
        into="opencl",
        direct=DirectCompute(es, source),
        sources=(source, "kernel"),
    )
    assert execution.executable(row)
    assert not execution.executable(
        replace(row, sources=(source.replace("~original", "original"), "kernel"))
    )
    (operand,), initial, expected = opencl_es_unsigned.samples(operation)
    n = execution.THREADS
    assert len(operand) == n and len(expected) == 2 * n and len(initial) == 2 * n + 8
    assert len(set(initial[:n])) == n
    assert (initial[:n] != expected[:n]).all()
    assert (initial[n:] == execution._UNWRITTEN).all()
    assert (expected[n:] == ~initial[:n]).all()
    assert (expected[n:] != execution._UNWRITTEN).all()
    record = {"version": "ES", "words": expected.tolist()}
    assert not opencl_from_gles._unverified(row, record)
    for i in (0, n - 1, n, 2 * n - 1):
        changed = expected.tolist()
        changed[i] ^= 1
        assert f"Word {i}:" in opencl_from_gles._unverified(
            row, {**record, "words": changed}
        )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_opencl_preserves_the_es_atomic_result_and_its_prior_word(monkeypatch):
    rows = []
    for name, operation in _UNSIGNED.items():
        partner, es = _members(name, operation)
        row = pairs.run_pair(es, "gles", "opencl", partner)
        assert execution.executable(row), row
        src, kernel = row.sources
        store = "b1[(i + 64u)] = (~original);"
        update = next(
            line for line in kernel.splitlines() if "uint original = atomic_" in line
        )
        assert store in kernel
        rows.extend(
            (
                row,
                replace(row, sources=(src, kernel.replace(store, ""))),
                replace(
                    row,
                    sources=(src, kernel.replace(update, "    uint original = b1[i];")),
                ),
                replace(row, sources=(src, kernel.replace("i + 64u", "i + 63u"))),
                replace(row, sources=(src, kernel.replace("&b1[i]", "&b1[0]"))),
            )
        )
    checked, used = execution.run(rows, opencl_from_gles.RUNTIME)
    assert set(used) == set(opencl_from_gles.DEVICES)
    for i in range(0, len(rows), 5):
        ok, returned, updated, overlap, shared = checked[i : i + 5]
        assert ok.outcome == "supported" and ok.runtime == opencl_from_gles.RUNTIME, ok
        assert returned.outcome == "wrong" and "Word 64:" in returned.detail, returned
        assert updated.outcome == "wrong" and "Word 0:" in updated.detail, updated
        for unsafe in (overlap, shared):
            assert not unsafe.runtime and "storage indexing" in unsafe.unrun, unsafe

    def unavailable(context, *, unsigned):
        assert unsigned
        raise RuntimeError("unexpected alignment")

    monkeypatch.setattr(opencl_atomics, "check_layout", unavailable)
    verdict = opencl_from_gles.dispatch(
        SimpleNamespace(context=None),
        {"translation": kernel, "inputs": ["uin"]},
        operation,
        lambda: pytest.fail("unsigned atomic launch without a proven ABI"),
    )
    assert "cannot verify the unsigned atomic layout" in verdict["unrun"]
