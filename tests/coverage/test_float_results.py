"""Paired sine and cosine readbacks for two-lane HLSL and Slang probes."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, float_results, lowering, probes
from tools.coverage.model import VOID, Feature, Param, Result, Signature, Type


def _row(language):
    pair = Type("float", (2,))
    feature = Feature(
        language,
        "function",
        "sincos",
        Signature(VOID, (Param(pair), Param(pair, "out"), Param(pair, "out"))),
        group="hlsl" if language == "slang" else "intrinsics",
        crossgl="sincos",
    )
    return Result(feature, "input", "supported")


@pytest.mark.parametrize("language", ["slang", "hlsl"])
def test_both_results_present_in_native_and_crossgl_buffers(language):
    f = _row(language).feature
    for target, kind in ((language, "float4"), ("crossgl", "vec4")):
        src = probes.build(f, target).source
        assert src.count("sincos(a0, a1, a2);") == 1
        assert f"outp[i] = {kind}(a1, a2);" in src
        baseline = probes.build(f, target, baseline=True).source
        assert "sincos" not in baseline
        assert f"outp[i] = {kind}(a0, a0);" in baseline


def test_only_the_native_pair_overload_and_single_float_input_have_a_reference():
    row = _row("hlsl")
    source = execution.inputs("fin")

    def prepare(r=row, device="vulkan-lavapipe", values=source):
        return float_results.prepare(r, device, ("fin",), (values,), execution.THREADS)

    expected = prepare()
    np.testing.assert_array_equal(expected, prepare(device="d3d12-warp"))
    np.testing.assert_array_equal(expected, prepare(_row("slang")))
    assert prepare(_row("slang"), "d3d12-warp") is None
    assert prepare(replace(row, reference="hlsl")) is None
    assert prepare(replace(row, into="spirv"), "d3d12-warp") is None
    assert prepare(values=source.view(np.uint32)) is None
    assert prepare(values=source[: execution.THREADS]) is None
    for change in (
        {"language": "metal"},
        {"group": "other"},
        {"category": "operator"},
        {"stage": "vertex"},
        {"signature": None},
        {"counterpart": row.feature.signature},
    ):
        assert not float_results.accepts(replace(row.feature, **change))


def test_each_lane_is_finite_checked_and_followed_by_the_original_guard():
    row = _row("slang")
    source = execution.inputs("fin")
    source[:3] = [0.0, np.pi / 2, -np.pi / 2]
    expected = float_results.prepare(
        row, "vulkan-lavapipe", ("fin",), (source,), execution.THREADS
    )
    np.testing.assert_allclose(expected[:8], [0, 1, 1, 0, 1, -1, 0, 0], atol=1e-7)
    count = execution.THREADS * execution.WORDS
    guard = execution._UNWRITTEN
    values = np.full(count, guard, np.uint32)
    values[: len(expected)] = expected.astype(np.float32).view(np.uint32)

    def check(output):
        return float_results.check_native(
            expected, output, count, guard, execution._ROUNDING * execution._LARGEST_DOT
        )

    assert check(values) == (True, {})
    for output in (values[:-1], values.view(np.float32)):
        assert not check(output)[0]
    for lane in (0, 1, 2, 3, len(expected) - 1):
        for word in (guard, 0x7FC00000, 0x7F800000, 0x40000000):
            changed = values.copy()
            changed[lane] = word
            ok, reason = check(changed)
            assert not ok and f"word {lane}," in reason["reason"]
    values[-1] = 0
    assert not check(values)[0]


@pytest.mark.parametrize("language", ["hlsl", "slang"])
def test_swapping_or_losing_either_sincos_result_is_detected(language, monkeypatch):
    if not lowering.can_lower(language):
        pytest.skip("requires the source compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    row = _row(language)
    source = probes.build(row.feature, language).source
    cases = [replace(row, sources=(source, source))]
    for pair in ("a2, a1", "a1, a1", "a2, a2"):
        changed = source.replace("float4(a1, a2)", f"float4({pair})")
        assert changed != source
        cases.extend(
            replace(row, sources=both)
            for both in ((source, changed), (changed, changed))
        )
    runtime = "vulkan-lavapipe"
    rows, used = execution.run(cases, runtime, workers=1)
    if not used:
        pytest.skip("no software device")
    assert used == [runtime] and len(rows) == 7
    assert rows[0].outcome == "supported" and rows[0].runtime == runtime
    for wrong, invalid in zip(rows[1::2], rows[2::2]):
        assert wrong.outcome == "wrong" and wrong.runtime == runtime
        assert invalid.outcome == "supported" and not invalid.runtime
        assert "native sincos wrote" in invalid.unrun
