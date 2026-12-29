"""Atomic built-ins return the old word even when they update the destination."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import atomic_results, execution, lowering, probes, spirv_input
from tools.coverage.features import spirv
from tools.coverage.model import VOID, Param, Result, Signature, Type

from .glsl_features import feature

_BOTH = ("Add", "And", "Exchange", "Max", "Min", "Or", "Xor")
_CASES = [
    *(("glsl", op) for op in (*_BOTH, "CompSwap")),
    *(("wgsl", op) for op in (*_BOTH, "Sub", "Load")),
    *(
        ("spirv", op)
        for op in (
            "And",
            "CompareExchange",
            "Exchange",
            "IAdd",
            "Or",
            "SMax",
            "SMin",
            "UMax",
            "UMin",
            "Xor",
        )
    ),
]


def _probe(language, op):
    if language == "spirv":
        opcode = "OpAtomic" + op
        spelling, scalar = spirv.CORE[opcode]
        word = Type(scalar or "uint")
        extra = [word] if op == "CompareExchange" else []
        return replace(
            feature(opcode, word, Param(word, "inout"), word, *extra),
            language=language,
            group="core-atomic",
            spelling=spelling,
            crossgl=spelling,
        )
    signed = language == "wgsl"
    word = Type("int" if signed else "uint")
    count = {"Load": 0, "CompSwap": 2}.get(op, 1)
    return replace(
        feature("atomic" + op, word, Param(word, "inout"), *([word] * count)),
        language=language,
        group="atomics" if signed else "atomic-memory-functions",
    )


@pytest.mark.parametrize("language,op", _CASES)
def test_keep_the_returned_word_and_cancel_the_second_store_in_the_baseline(
    language, op
):
    f = _probe(language, op)
    assert atomic_results.accepts(f)
    slot = f"outp[i + {execution.THREADS}u]"
    native = replace(f, language="glsl") if language == "spirv" else f
    if language == "spirv":
        assert not atomic_results.accepts(native)
    for dialect, item in ((native.language, native), ("crossgl", f)):
        source = probes.build(item, dialect).source
        baseline = probes.build(item, dialect, baseline=True).source
        assert source.count(f"= {f.crossgl}(") == 1 and f"{f.crossgl}(" not in baseline
        address = "&" if dialect == "wgsl" else ""
        store = (
            f"atomicStore({address}{slot}, ~original);"
            if language == "wgsl"
            else f"{slot} = ~original;"
        )
        assert store in source and store in baseline
    for change in (
        {"group": "other"},
        {"language": "webgl"},
        {"stage": "fragment"},
        {"name": "atomicStore", "crossgl": "atomicStore"},
        {"counterpart": f.signature},
        {"target": "other"},
        {"spelling": "atomicStore"},
        {"signature": Signature(VOID, f.signature.params)},
        {"signature": Signature(f.signature.result, f.signature.params[1:])},
    ):
        assert not atomic_results.accepts(replace(f, **change))


@pytest.mark.parametrize("language,op", _CASES)
def test_every_changed_word_requires_the_previous_value_as_well_as_the_update(
    language, op
):
    f = _probe(language, op)
    n = execution.THREADS
    native = replace(f, language="glsl") if language == "spirv" else f
    (buffer,) = execution.input_buffers(probes.build(native, native.language).source)
    data = execution.probe_inputs(f, buffer)
    args = n, execution.WORDS, execution._UNWRITTEN
    prepare = atomic_results.prepare
    initial, expected = prepare(f, (buffer,), (data,), *args)
    before, after = initial[:n], expected[:n]
    assert len(np.unique(before)) == n
    assert np.array_equal(expected[n : 2 * n], ~before)
    assert np.all(expected[n : 2 * n] != execution._UNWRITTEN)
    assert np.all(expected[2 * n :] == execution._UNWRITTEN)
    changed = np.flatnonzero(before != after)
    if op == "Load":
        assert not len(changed)
    else:
        assert len(changed)
    if f.crossgl == "atomicCompSwap":
        assert np.array_equal(before == data[:n], before != after)
        assert after[0] == data[1] and after[1] == before[1]
        assert 0 < len(changed) < n
    if f.crossgl in ("atomicMax", "atomicMin"):
        assert 0 < len(changed) < n
        # The same high bit reverses the ordering against a small operand.
        assert before[1] > 0x7FFFFFFF and 0 <= data[1] < 16
        take_old = (data.dtype == np.int32) == (f.crossgl == "atomicMin")
        assert after[1] == (before[1] if take_old else data[1])
    assert atomic_results.check_native(expected, expected, n)[0]
    for lane in changed:
        # Returning the new word or losing the update must each fail independently.
        for position, wrong in ((lane, before[lane]), (lane + n, ~after[lane])):
            bad = expected.copy()
            bad[position] = wrong
            assert not atomic_results.check_native(expected, bad, n)[0]
    for position in (n - 1, 2 * n - 1, 2 * n):
        bad = expected.copy()
        bad[position] ^= np.uint32(1)
        assert not atomic_results.check_native(expected, bad, n)[0]
    assert prepare(f, ("other",), (data,), *args) == (None, None)
    assert prepare(f, (buffer,), (data[: n - 1],), *args) == (None, None)
    assert prepare(f, (buffer,), (data.astype(np.float64),), *args) == (None, None)


@pytest.mark.parametrize(
    "language,op,runtime",
    [
        ("glsl", "CompSwap", "opengl-llvmpipe"),
        ("wgsl", "Load", "vulkan-lavapipe"),
        ("wgsl", "Sub", "vulkan-lavapipe"),
        ("spirv", "SMin", "vulkan-lavapipe"),
    ],
)
def test_native_and_translated_word_checks_on_the_device(
    language, op, runtime, monkeypatch
):
    if language == "wgsl" and not lowering.can_lower(language):
        pytest.skip("requires Naga and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    f = _probe(language, op)
    if language == "spirv":
        if not lowering.can_lower("glsl"):
            pytest.skip("requires glslang and SPIR-V tools")
        source = spirv_input.build(f).source
        bad_prior = source.replace("OpNot ", "OpCopyObject ")
        bad_update = source.replace("OpAtomicSMin ", "OpAtomicSMax ")
    else:
        source = probes.build(f, language).source
        bad_prior = source.replace("~original", "original")
        update = (
            "atomicStore(&outp[i], 37);" if language == "wgsl" else "outp[i] = 37u;"
        )
        bad_update = source.replace("\n}", f"\n    {update}\n}}")
    row = Result(f, "input", "supported", sources=(source, source))
    assert bad_prior != source and bad_update != source
    cases = [row]
    for bad in (bad_prior, bad_update):
        cases.extend(replace(row, sources=(native, bad)) for native in (source, bad))
    rows, used = execution.run(cases, runtime, workers=1)
    if not used:
        pytest.skip("no software device")
    assert used == [runtime] and len(rows) == 5
    assert rows[0].outcome == "supported" and rows[0].runtime == runtime
    for wrong, reference in zip(rows[1::2], rows[2::2]):
        assert wrong.outcome == "wrong" and wrong.runtime == runtime
        assert not reference.runtime and reference.outcome == "supported"
        assert "native atomic" in reference.unrun
