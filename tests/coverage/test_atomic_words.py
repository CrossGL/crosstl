"""Atomic built-ins return the old word even when they update the destination."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from tools.coverage import (
    atomic_results,
    execution,
    lowering,
    probes,
    semantic,
    spirv_input,
)
from tools.coverage.features import rust, spirv
from tools.coverage.model import VOID, Param, Result, Signature, Type

from .glsl_features import feature

_BOTH = ("Add", "And", "Exchange", "Max", "Min", "Or", "Xor")
_CASES = [
    *(
        ("rust", op)
        for op in (
            "and",
            "compare_exchange",
            "exchange",
            "i_add",
            "i_sub",
            "or",
            "s_max",
            "s_min",
            "u_max",
            "u_min",
            "xor",
        )
    ),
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
    if language == "rust":
        name = "atomic_" + op
        word = Type("int" if op.startswith("s_") else "uint")
        compare = op == "compare_exchange"
        params = (Param(word, "inout"), Param(word)) + (
            (Param(word),) if compare else ()
        )
        constants = ["_", "{ Scope::Subgroup as u32 }", "{ Semantics::NONE.bits() }"]
        if compare:
            constants.append(constants[-1])
        spelling = f"unsafe {name}::<{', '.join(constants)}>"
        return rust._feature(
            name,
            "arch",
            Signature(word, params),
            spelling,
            "",
            "compute",
            {"atomic" + op for op in _BOTH},
        )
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
        if dialect == "rust":
            call = f"= unsafe {{ {f.name}::<"
            assert source.count(call) == 1 and f.name not in baseline
            store = f"outp[i + {execution.THREADS}] = !original;"
            assert store in source and store in baseline
            value = "a2" if op == "compare_exchange" else "a1"
            assert f"outp[i] = {value};" in baseline
            assert "outp[i] = " not in source
            continue
        operation = f.crossgl.split("(", 1)[0]
        assert source.count(f"= {operation}(") == 1 and f"{operation}(" not in baseline
        if op == "compare_exchange":
            assert "atomicCompSwap(outp[i], a2, a1)" in source
        if op == "i_sub":
            assert "atomicAdd(outp[i], -a1)" in source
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
        {"crossgl": "atomicStore"},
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
    if op == "compare_exchange":
        matched = before == data[1 : n + 1]
        assert np.array_equal(after[matched], data[:n][matched])
        assert np.array_equal(after[~matched], before[~matched])
        assert after[-1] == data[n - 1] and after[0] == before[0]
        assert 0 < len(changed) < n
    if op == "i_sub":
        assert np.array_equal(after, (before.astype(np.int64) - data[:n]) % (1 << 32))
        assert any(before < data[:n])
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
        ("rust", "compare_exchange", "vulkan-lavapipe"),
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
    elif language == "rust":
        if not lowering.can_lower("rust"):
            pytest.skip("requires rust-gpu and SPIR-V tools")
        # The five comparisons compile the same three shaders.
        monkeypatch.setattr(lowering, "lower", lru_cache(None)(lowering.lower))
        assert semantic.lower(f) == ("OpAtomicCompareExchange", "")
        source = probes.build(f, language).source
        bad_prior = source.replace("!original", "original")
        bad_update = source.replace("a1, a2)", "a2, a1)")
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
