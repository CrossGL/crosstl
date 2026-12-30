"""Both OpenCL C rounding probes must see their distinct halfway behavior."""

import math
import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution
from tools.coverage import opencl_compute as host
from tools.coverage import opencl_rounding, probes, runner
from tools.coverage.model import Feature, Param, Result, Signature, Type

_FLOAT = Type("float")
_NAMES = {"round": "round", "rint": "roundEven"}


def _feature(name):
    return Feature(
        "opencl",
        "function",
        name,
        Signature(_FLOAT, (Param(_FLOAT),)),
        group="math",
        crossgl=_NAMES[name],
    )


def _expected(value, name):
    numerator, denominator = abs(float(value)).as_integer_ratio()
    integral, remainder = divmod(numerator, denominator)
    if remainder * 2 > denominator or (
        remainder * 2 == denominator and (name == "round" or integral % 2)
    ):
        integral += 1
    return np.float32(math.copysign(integral, value)).view(np.uint32)


@pytest.mark.parametrize("name", _NAMES)
def test_both_uploads_have_exact_expected_words(name):
    count = execution.THREADS
    first = host._input(name, "math", "fin")
    original = first.copy()
    extra, expected = opencl_rounding.prepare(name, first, count)
    assert first.tobytes() == original.tobytes()
    assert extra.dtype == np.float32 and extra.shape == first.shape
    assert {0, 0x80000000} <= set(extra[:count].view(np.uint32))
    for tie in (0.5, 1.5, 2.5, 3.5):
        assert {tie, -tie} <= set(extra[:count])
    for tie in (0.5, 2.5):
        for direction in (0, 10):
            near = np.nextafter(np.float32(tie), np.float32(direction))
            assert {near, -near} <= set(extra[:count])
    assert len(expected) == 2 * count
    assert list(expected) == [
        _expected(value, name) for sample in (first, extra) for value in sample[:count]
    ]
    assert {0, 0x80000000} <= set(expected[count:])
    for invalid in (first[: count - 1], first.astype(np.float64), first[:, None]):
        assert opencl_rounding.prepare(name, invalid, count) is None


@pytest.mark.parametrize("name", _NAMES)
def test_only_direct_scalar_rows_are_eligible(name):
    feature = _feature(name)
    source = probes.build(feature, "opencl").source
    row = Result(feature, "input", "supported", sources=(source, source))
    assert host.accepts(row)
    assert not host.accepts(replace(row, direction="pair", into="gles"))
    assert not host.accepts(replace(row, reference="other"))
    for changes in (
        {"signature": Signature(Type("float", (2,)), (Param(_FLOAT),))},
        {"crossgl": "floor"},
        {"category": "operator"},
        {"target": "vulkan"},
        {"counterpart": "other"},
    ):
        assert not host.accepts(replace(row, feature=replace(feature, **changes)))
    wider = source.replace("float* outp", "float2* outp")
    assert wider != source
    assert not host.accepts(replace(row, sources=(wider, wider)))


def _damage(text, name, mode):
    call = f"{name}(a0)"
    replacement = {
        "swap": "round(a0)" if name == "rint" else "rint(a0)",
        "zero": f"a0 == 0.0f ? fabs({call}) : {call}",
        "word": f"i == 63u && a0 < 0.0f ? as_float(as_uint({call}) ^ 1u) : {call}",
    }[mode]
    assert text.count(call) == 1
    return text.replace(call, replacement)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL"
)
@pytest.mark.parametrize("call", range(4))
@pytest.mark.parametrize("damage", ["guard", "short", "shape", "dtype"])
def test_each_upload_requires_its_own_complete_readback(monkeypatch, call, damage):
    feature = _feature("rint")
    source = probes.build(feature, "opencl").source
    row = Result(feature, "input", "supported", sources=(source, source))
    started = []
    seen = []

    def dispatch(queue, source, inputs, initial, local_size):
        (values,) = inputs
        seen.append(values.copy())
        words = np.array(
            [_expected(value, feature.name) for value in values[: execution.THREADS]]
        )
        if len(seen) - 1 != call:
            return words
        if damage == "guard":
            return None
        if damage == "short":
            return words[:-1]
        if damage == "shape":
            return words[:, None]
        return words.astype(np.int32)

    monkeypatch.setattr(host, "_dispatch", dispatch)
    verdict = host._compare(
        None,
        feature.name,
        feature.group,
        row.sources,
        lambda: started.append(len(seen)),
    )
    result = host._judge(row, verdict)
    np.testing.assert_array_equal(seen[0], host._input("rint", "math", "fin"))
    assert started == ([2] if call >= 2 else [])
    if call >= 2:
        assert seen[0].tobytes() == seen[2].tobytes()
        if len(seen) > 3:
            assert seen[1].tobytes() == seen[3].tobytes()
    if call >= 2 and damage == "guard":
        assert result.outcome == "wrong" and result.runtime == host.RUNTIME
    else:
        assert not result.runtime and result.outcome == "supported" and result.unrun


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_native_and_generated_rounding_must_match_on_every_lane():
    cases = []
    for name in _NAMES:
        for build in (runner.run_input, runner.run_output):
            row = build(_feature(name), "opencl")
            assert row.outcome == "supported" and execution.executable(row)
            native, translated = row.sources
            bad = _damage(native, name, "swap")
            cases.extend(
                (
                    row,
                    *(
                        replace(row, sources=(native, _damage(translated, name, mode)))
                        for mode in ("swap", "zero", "word")
                    ),
                    replace(row, sources=(bad, translated)),
                    replace(row, sources=(bad, _damage(translated, name, "swap"))),
                )
            )
    results, used = execution.run(cases, host.RUNTIME, workers=1)
    assert used == [host.RUNTIME] and len(results) == len(cases)
    for start in range(0, len(cases), 6):
        good, swapped, zero, last, native, both = results[start : start + 6]
        assert good.outcome == "supported" and good.runtime == host.RUNTIME
        for row in (swapped, zero, last):
            assert row.outcome == "wrong" and row.runtime == host.RUNTIME
            assert execution.DIVERGED in row.detail and "second dispatch" in row.detail
        assert "0x80000000" in zero.detail and "0x00000000" in zero.detail
        assert f"word {2*execution.THREADS-1}," in last.detail
        for row in (native, both):
            assert row.outcome == "supported" and not row.runtime
            assert opencl_rounding.MISMATCH in row.unrun and not row.runtime_failures
