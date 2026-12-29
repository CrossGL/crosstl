"""An exchange must return the previous value as well as updating memory."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import atomic_results, execution, lowering, probes
from tools.coverage.model import VOID, Feature, Param, Result, Signature, Type

_VULKAN_CASES = [
    ("hlsl", "InterlockedCompareExchange", "uint"),
    ("slang", "InterlockedCompareExchange", "int"),
    ("hlsl", "InterlockedExchange", "float"),
]
_CASES = [
    *_VULKAN_CASES,
    ("hlsl", "InterlockedCompareExchangeFloatBitwise", "float"),
]


def _feature(language, name, scalar):
    word = Type(scalar)
    arguments = (Param(word),) * (1 if name == "InterlockedExchange" else 2)
    return Feature(
        language,
        "function",
        name,
        Signature(VOID, (Param(word, "inout"), *arguments, Param(word, "out"))),
        group="intrinsics" if language == "hlsl" else "hlsl",
        crossgl=name,
    )


@pytest.mark.parametrize("language,name,scalar", _CASES)
def test_same_two_output_ranges_in_baseline_and_both_languages(language, name, scalar):
    f = _feature(language, name, scalar)
    assert atomic_results.accepts(f)
    op = "-" if scalar == "float" else "~"
    arg = "a2" if name == "InterlockedExchange" else "a3"
    slot = f"outp[i + {execution.THREADS}u] = {op}"
    for dialect in (language, "crossgl"):
        source = probes.build(f, dialect).source
        baseline = probes.build(f, dialect, baseline=True).source
        assert source.index(f"{name}(outp[i],") < source.index(f"{slot}{arg};")
        assert f"{name}(" not in baseline and f"{slot}a1;" in baseline
    for change in (
        {"group": "other"},
        {"category": "method"},
        {"stage": "fragment"},
        {"name": f"RWByteAddressBuffer.{name}"},
        {"crossgl": "atomicExchange"},
        {"signature": Signature(VOID, f.signature.params[:-1])},
        {"counterpart": f.signature},
        {"extension": "other"},
    ):
        assert not atomic_results.accepts(replace(f, **change))


@pytest.mark.parametrize("language,name,scalar", _CASES)
def test_check_original_update_and_padding_on_the_actual_input_words(
    language, name, scalar
):
    f = _feature(language, name, scalar)
    buffer = {"float": "fin", "uint": "uin", "int": "iin"}[scalar]
    data = execution.probe_inputs(f, buffer)
    n, fill = execution.THREADS, execution._UNWRITTEN

    def prepare(names=(buffer,), inputs=(data,)):
        initial, expected = atomic_results.prepare(
            f, names, inputs, n, execution.WORDS, fill
        )
        assert initial is None
        return expected

    assert prepare(()) is None and prepare(inputs=()) is None
    assert prepare(inputs=(data[:n],)) is None
    assert prepare(inputs=(data.view(np.uint8),)) is None
    expected = prepare()
    assert expected.shape == (n * execution.WORDS,)
    original = fill ^ (0x80000000 if scalar == "float" else 0xFFFFFFFF)
    assert (expected[n : 2 * n] == original).all() and original != fill
    assert (expected[2 * n :] == fill).all()
    source = data.view(np.uint32)
    for i in range(n):
        if name == "InterlockedExchange":
            assert expected[i] == source[i]
        else:
            assert expected[i] == (source[i + 1] if source[i] == fill else fill)
    assert (expected[:n] == fill).any() and (expected[:n] != fill).any()

    def check(output):
        return atomic_results.check_native(expected, output, n)

    assert check(expected)[0]
    assert not check(expected[:-1])[0] and not check(expected.view(np.float32))[0]
    for i, part in (
        (0, "updated word"),
        (n - 1, "updated word"),
        (n, "original word"),
        (2 * n - 1, "original word"),
        (2 * n, "guard"),
        (-1, "guard"),
    ):
        changed = expected.copy()
        changed[i] ^= np.uint32(1)
        ok, detail = check(changed)
        assert not ok and part in detail["reason"]


@pytest.mark.parametrize("language,name,scalar", _VULKAN_CASES)
def test_vulkan_requires_the_prior_word_and_an_independent_reference(
    language, name, scalar, monkeypatch
):
    if not lowering.can_lower(language):
        pytest.skip("requires the source compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    f = _feature(language, name, scalar)
    source = probes.build(f, language).source
    row = Result(f, "input", "supported", sources=(source, source))
    slot = f"outp[i + {execution.THREADS}u] = "
    arg = "a2" if name == "InterlockedExchange" else "a3"
    cases = [row]
    for mutated in (
        source.replace(slot, f"{arg} = 123;\n    {slot}"),
        source.replace(slot, f"outp[i] = 123;\n    {slot}"),
        source.replace(slot, f"outp[i + {2 * execution.THREADS}u] = "),
    ):
        assert source != mutated
        cases.extend(
            replace(row, sources=(first, mutated)) for first in (source, mutated)
        )
    runtime = "vulkan-lavapipe"
    rows, used = execution.run(cases, runtime, workers=1)
    if not used:
        pytest.skip("no Vulkan software device")
    assert used == [runtime] and len(rows) == 7
    assert rows[0].outcome == "supported" and rows[0].runtime == runtime
    for wrong, bad_native in zip(rows[1::2], rows[2::2]):
        assert wrong.outcome == "wrong" and wrong.runtime == runtime
        assert "native interlocked" in bad_native.unrun
        assert not bad_native.runtime and bad_native.outcome == "supported"
