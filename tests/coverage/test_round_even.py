"""The same Vulkan rounding modules must pass both random and exact halfway inputs."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import runner
from tools.coverage import (
    execution,
    features,
    lowering,
    nearest_even,
    probes,
    validators,
)
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

from .test_execution_rounding import module

_RUNTIME = "vulkan-lavapipe"


def _probe(language="spirv", name="RoundEven", width=3, target=""):
    value = Type("float", (width,))
    feature = Feature(language, "function", name, Signature(value, (Param(value),)))
    return Result(feature, PAIR if target else "input", "supported", into=target)


@pytest.mark.parametrize(
    "language,name,width",
    [
        ("gles", "roundEven", 3),
        ("glsl", "roundEven", 3),
        ("wgsl", "round", 3),
        ("hlsl", "round", 2),
        ("slang", "rint", 2),
        ("spirv", "RoundEven", 3),
    ],
)
def test_every_component_exercises_both_signs_and_both_parities(language, name, width):
    target = "glsl" if language == "spirv" else "spirv"
    probe = _probe(language, name, width, target)
    assert nearest_even.accepts(probe, _RUNTIME)
    assert not nearest_even.accepts(replace(probe, reference="stand-in"), _RUNTIME)
    feature = probe.feature
    data = execution.inputs("fin")
    (values,), (oracle, op, count, _) = nearest_even.alternate(
        feature,
        ("fin",),
        (data,),
        execution.THREADS,
        execution.WORDS,
        execution._UNWRITTEN,
    )
    assert op == name
    assert values.dtype == np.float32
    assert values.shape == data.shape and np.array_equal(data, execution.inputs("fin"))
    stride = 4 if width == 3 else width
    assert count == execution.THREADS * stride
    written = oracle[:count].reshape(-1, stride)
    assert np.all(oracle[count:] == execution._UNWRITTEN)
    assert np.all(written[:, width:] == execution._UNWRITTEN)
    for component in range(width):
        samples = values[component : component + execution.THREADS]
        for value, rounded in [
            (0.0, 0.0),
            (0.5, 0.0),
            (1.5, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (2.5 - 2**-22, 2.0),
            (2.5 + 2**-22, 3.0),
            (0.5 + 2**-24, 1.0),
        ]:
            for sign in (1, -1):
                indices = samples.view(np.uint32) == np.float32(sign * value).view(
                    np.uint32
                )
                assert indices.any()
                expected = np.float32(sign * rounded).view(np.uint32)
                assert np.all(written[indices, component] == expected)


def test_only_the_defined_operations_and_exact_reference_layouts_use_the_dispatch():
    for language, name, width in [
        ("glsl", "round", 3),
        ("gles", "round", 3),
        ("spirv", "Round", 3),
        ("slang", "round", 2),
        ("rust", "round", 2),
        ("hlsl", "round", 3),
    ]:
        target = "glsl" if language == "spirv" else "spirv"
        assert not nearest_even.accepts(_probe(language, name, width, target), _RUNTIME)
    assert not nearest_even.accepts(_probe("hlsl", "round", 2), "d3d12-warp")
    assert not nearest_even.accepts(_probe("glsl", "roundEven"), "opengl-llvmpipe")
    assert not nearest_even.accepts(_probe(target="opencl"), _RUNTIME)
    for name, data in [
        ("iin", np.zeros(112, np.float32)),
        ("fin", np.zeros(65, np.float32)),
        ("fin", np.zeros(112, np.uint32)),
    ]:
        assert (
            nearest_even.alternate(_probe().feature, (name,), (data,), 64, 16, 0)
            is None
        )


def _dispatch(monkeypatch, tmp_path, fault="", *, preserve=False, pair=False):
    source = 'OpEntryPoint GLCompute %main "main"\n' + module("%v3float")
    if preserve:
        source += "\nOpExecutionMode %main SignedZeroInfNanPreserve 32"
    probe = replace(_probe(target="glsl" if pair else ""), sources=(source, source))
    monkeypatch.setattr(execution, "as_spirv", lambda language, source, **kw: source)
    submitted = []

    def run_suite(cases, *args, **kwargs):
        records = []
        for case in cases:
            role = case.id.rsplit("-", 1)[1]
            extra = case.id.startswith("halfway-")
            (values,) = case.inputs
            if not extra:
                assert np.array_equal(values, execution.inputs("fin"))
            submitted.append((case.src, extra, case.slots))
            samples = values[np.arange(execution.THREADS)[:, None] + np.arange(3)]
            rounded = np.rint(samples)
            if fault == "both" or (fault == "away" and role == "translated"):
                rounded = np.copysign(
                    np.floor(np.abs(samples.astype(float)) + 0.5), samples
                )
            if extra and (
                fault == "unsigned" or (fault == "flip" and role == "translated")
            ):
                rounded[rounded == 0] = 0.0
            output = np.full(case.out_count, execution._UNWRITTEN, np.uint32)
            output[: 4 * execution.THREADS].reshape(-1, 4)[:, :3] = rounded.astype(
                np.float32
            ).view(np.uint32)
            if extra and role == "translated" and fault in {"last", "padding"}:
                output[4 * execution.THREADS - (2 if fault == "last" else 1)] ^= 1
            if extra and role == "translated" and fault == "short":
                output = output[:-1]
            if extra and role == "translated" and fault == "type":
                output = output.astype(np.uint64)
            if extra and role == "native" and fault == "short-native":
                output = output[:1]
            matched, info = case.check(case.inputs, output)
            record = dict(
                case=case.id,
                runtime=_RUNTIME,
                outcome="preserved" if matched else "diverged",
                numericalMatch=matched,
                comparison=info,
                inputUnchanged=True,
                outputGuardIntact=True,
                execution=dict(status="executed", runtime=_RUNTIME),
            )
            if role == "translated" and fault == "first-rejected":
                if extra:
                    continue
                record["outcome"] = "driver-rejected"
            if extra and role == "translated":
                if fault == "missing":
                    continue
                if fault == "duplicate":
                    records.append(record)
                if fault == "runtime":
                    record["execution"]["runtime"] = "d3d12-warp"
                if fault == "guard":
                    record["outputGuardIntact"] = False
                if fault == "compile-only":
                    record.pop("execution")
                if fault == "driver":
                    record["outcome"] = "driver-rejected"
            records.append(record)
        return records

    monkeypatch.setattr(runner, "run_suite", run_suite)
    selected = {"spirv": [(SimpleNamespace(id=_RUNTIME), None)]}
    results, skipped = execution._execute(
        "spirv", [(0, probe)], selected, tmp_path, pair
    )
    assert not skipped and len(submitted) == 4
    for original, alternate in zip(submitted[::2], submitted[1::2]):
        assert not original[1] and alternate == (original[0], True, original[2])
    *fields, floating = results[0]
    return execution._judge(probe, *fields, 0, floating=floating)


@pytest.mark.parametrize(
    "fault", ["away", "last", "padding", "flip", "driver", "first-rejected"]
)
def test_a_second_dispatch_can_fail_the_translation(monkeypatch, tmp_path, fault):
    result = _dispatch(monkeypatch, tmp_path, fault)
    assert (result.outcome, result.runtime) == ("wrong", _RUNTIME)
    if fault not in {"driver", "first-rejected"}:
        assert "halfway rounding dispatch" in result.detail


def test_the_same_fault_on_both_sides_cannot_pass(monkeypatch, tmp_path):
    result = _dispatch(monkeypatch, tmp_path, "both")
    assert not result.runtime and "its native probe diverged" in result.unrun
    assert "halfway values round to even" in result.unrun


def test_only_the_native_preservation_mode_requires_signed_zero_of_the_oracle(
    monkeypatch, tmp_path
):
    assert _dispatch(monkeypatch, tmp_path).runtime == _RUNTIME
    assert _dispatch(monkeypatch, tmp_path, "unsigned").runtime == _RUNTIME
    result = _dispatch(monkeypatch, tmp_path, "unsigned", preserve=True)
    assert not result.runtime and "expected 0x80000000" in result.unrun


def test_mixed_compilers_require_the_sign_when_both_modules_preserve_it(
    monkeypatch, tmp_path
):
    free = _dispatch(monkeypatch, tmp_path, "flip", pair=True)
    assert (free.outcome, free.runtime) == ("supported", _RUNTIME)
    exact = _dispatch(monkeypatch, tmp_path, "flip", pair=True, preserve=True)
    assert (exact.outcome, exact.runtime) == ("wrong", _RUNTIME)
    assert "0x00000000" in exact.detail and "0x80000000" in exact.detail


def test_short_native_readback_is_not_a_numeric_failure(monkeypatch, tmp_path):
    result = _dispatch(monkeypatch, tmp_path, "short-native")
    assert not result.runtime and "no run of its native probe" in result.unrun


@pytest.mark.parametrize(
    "fault",
    ["missing", "duplicate", "runtime", "guard", "compile-only", "short", "type"],
)
def test_incomplete_companion_evidence_is_unmeasured(monkeypatch, tmp_path, fault):
    result = _dispatch(monkeypatch, tmp_path, fault)
    assert result.outcome == "supported" and not result.runtime
    assert "no run of its translation" in result.unrun


def test_one_wrong_halfway_component_on_lavapipe(monkeypatch):
    if not validators.available("spirv") or not lowering.can_lower("hlsl"):
        pytest.skip("requires DXC and SPIR-V tools")
    if not runner.select_runtimes(_RUNTIME, ["spirv"])["spirv"][0][1].available:
        pytest.skip("requires the software Vulkan device")
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    feature = next(f for f in features.load("hlsl", offline=True) if f.name == "round")
    source = probes.build(feature, "hlsl").source
    changed = source.replace(
        "outp[i] = r;", "if (a0.y == -2.5) r.y = -3.0;\n    outp[i] = r;"
    )
    assert changed != source
    cases = [
        Result(feature, "input", "supported", sources=(native, translated))
        for native in (source, changed)
        for translated in (source, changed)
    ]
    (good, wrong, bad_native, both), devices = execution.run(cases, _RUNTIME, workers=1)
    assert devices == [_RUNTIME] and good.runtime == wrong.runtime == _RUNTIME
    assert good.outcome == "supported" and wrong.outcome == "wrong"
    assert "halfway rounding dispatch" in wrong.detail
    for result in (bad_native, both):
        assert not result.runtime and "its native probe diverged" in result.unrun
        assert "expected 0xc0000000" in result.unrun
