"""Classification probes must produce both mask values on the measured device."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner as harness
from tools.coverage import execution, float_predicates, probes
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

from .execution_cases import fake_harness

VULKAN = "vulkan-lavapipe"
OPENGL = "opengl-llvmpipe"


def _probe(language, name, width):
    signature = Signature(Type("bool", (width,)), (Param(Type("float", (width,))),))
    feature = Feature(language, "function", name, signature, crossgl=name)
    return Result(feature, "input", "supported")


@pytest.mark.parametrize(
    "language,name,width,truth",
    [
        ("glsl", "isinf", 3, (6, 7)),
        ("glsl", "isnan", 3, (8, 9)),
        ("hlsl", "isfinite", 2, (0, 1, 2, 3, 4, 5)),
        ("hlsl", "isinf", 2, (6, 7)),
        ("hlsl", "isnan", 2, (8, 9)),
        ("hlsl", "isnormal", 2, (2, 3, 4, 5)),
        ("slang", "isfinite", 2, (0, 1, 2, 3, 4, 5)),
        ("slang", "isinf", 2, (6, 7)),
        ("slang", "isnan", 2, (8, 9)),
        ("spirv", "OpIsInf", 3, (6, 7)),
        ("spirv", "OpIsNan", 3, (8, 9)),
        ("rust", "Vec3::is_finite_mask", 3, (0, 1, 2, 3, 4, 5)),
        ("rust", "Vec3::is_nan_mask", 3, (8, 9)),
    ],
)
def test_row_and_pair_read_the_first_component_of_each_invocation(
    language, name, width, truth
):
    target = "hlsl" if language == "glsl" else "glsl"
    row = _probe(language, name, width)
    for result in row, replace(row, direction=PAIR, into=target):
        data = execution.inputs("fin")
        expected = float_predicates.prepare(
            result, VULKAN, ("fin",), (data,), execution.THREADS
        )
        assert tuple(np.flatnonzero(expected[:10])) == truth
        assert set(expected) == {0, 1} and expected.dtype == np.uint32
        assert np.isnan(data[8:10]).all() and np.isinf(data[6:8]).all()
        np.testing.assert_array_equal(data[::2][:5], -data[1::2][:5])
        np.testing.assert_array_equal(data[10:], execution.inputs("fin")[10:])


def _rust_predicate(name, argument):
    signature = Signature(Type("bool"), (Param(argument),))
    feature = Feature("rust", "function", name, signature, crossgl=name)
    return Result(feature, "output", "supported")


@pytest.mark.parametrize(
    "method,truth",
    [
        ("is_finite", (0, 1, 2, 3, 4, 5, 10, 11, 12, 13)),
        ("is_infinite", (6, 7)),
        ("is_nan", (8, 9)),
        ("is_normal", (2, 3, 4, 5)),
        ("is_subnormal", (10, 11, 12, 13)),
    ],
)
def test_rust_scalar_categories(method, truth):
    row = _rust_predicate("Float::" + method, Type("float"))
    data = execution.inputs("fin")
    expected = float_predicates.prepare(
        row, VULKAN, ("fin",), (data,), execution.THREADS
    )
    assert tuple(np.flatnonzero(expected[:14])) == truth
    if method in ("is_normal", "is_subnormal"):
        assert np.all((np.abs(data[10:14]) > 0) & (np.abs(data[10:14]) < 2.0**-126))


@pytest.mark.parametrize(
    "receiver,argument,width",
    [
        ("Mat4", Type("float", (4, 4)), 16),
        ("Quat", Type.other("Quat"), 4),
        ("Vec3", Type("float", (3,)), 3),
    ],
)
@pytest.mark.parametrize("method", ["is_finite", "is_nan"])
def test_rust_reductions_cover_each_component_independently(
    receiver, argument, width, method
):
    row = _rust_predicate(receiver + "::" + method, argument)
    data = execution.inputs("fin")
    expected = float_predicates.prepare(
        row, VULKAN, ("fin",), (data,), execution.THREADS
    )
    samples = [data[i : i + width] for i in range(execution.THREADS)]
    if method == "is_nan":
        truth = [np.isnan(values).any() for values in samples]
    else:
        truth = [np.isfinite(values).all() for values in samples]
    np.testing.assert_array_equal(expected, truth)
    # Only a single component can explain a change from the all-finite case.
    # This catches omitted columns and reductions on just the first lane.
    for lane in range(width):
        assert any(
            np.isnan(values[lane]) and np.isfinite(values).sum() == width - 1
            for values in samples
        )
    assert set(expected) == {0, 1}


def test_masks_do_not_change_other_devices_shapes_or_stand_ins():
    row = _probe("hlsl", "isnan", 2)
    before = execution.inputs("fin")
    data = before.copy()
    for runtime, result, names in (
        ("d3d12-warp", row, ("fin",)),
        (OPENGL, row, ("fin",)),
        ("vulkan-moltenvk", row, ("fin",)),
        (VULKAN, row, ("iin",)),
        (VULKAN, replace(row, reference="hlsl"), ("fin",)),
        (VULKAN, _probe("hlsl", "isnan", 3), ("fin",)),
        (VULKAN, _probe("hlsl", "sin", 2), ("fin",)),
        (VULKAN, _probe("metal", "isnan", 3), ("fin",)),
        (VULKAN, _rust_predicate("Quat::is_nan", Type("float", (4,))), ("fin",)),
        (VULKAN, _rust_predicate("Vec3::is_normalized", Type("float", (3,))), ("fin",)),
        (VULKAN, _rust_predicate("Vec3::is_nan_mask", Type("float", (3,))), ("fin",)),
    ):
        assert (
            float_predicates.prepare(result, runtime, names, (data,), execution.THREADS)
            is None
        )
        np.testing.assert_array_equal(before, data)


def test_native_readback_checks_unwritten_lanes_and_the_unused_tail():
    expected = np.array([0, 1], np.uint32)
    output = np.array([0, 1, execution._UNWRITTEN], np.uint32)
    check = float_predicates.check_native
    assert check(expected, output, execution._UNWRITTEN) == (True, {})
    assert not check(expected, output[:1], execution._UNWRITTEN)[0]
    output[-1] = 0
    assert not check(expected, output, execution._UNWRITTEN)[0]


@pytest.mark.parametrize(
    "bad_reference,bad_translation",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_a_constant_reference_cannot_certify_a_constant_translation(
    monkeypatch, bad_reference, bad_translation
):
    row = _probe("glsl", "isnan", 3)
    source = probes.build(row.feature, "glsl").source
    fake_harness(monkeypatch, "preserved", 0, OPENGL)

    def run(cases, *args, **kwargs):
        for case in cases:
            native = case.id.endswith("-native")
            output = np.full(case.out_count, execution._UNWRITTEN, np.uint32)
            broken = bad_reference if native else bad_translation
            output[: case.threads] = (
                0 if broken else np.isnan(case.inputs[0][: case.threads])
            )
            correct, detail = case.check(case.inputs, output)
            yield {
                "case": case.id,
                "outcome": "preserved" if correct else "diverged",
                "runtime": OPENGL,
                "execution": {"status": "executed"},
                "numericalMatch": correct,
                "comparison": detail,
            }

    monkeypatch.setattr(harness, "run_suite", run)
    [result], _ = execution.run(
        [replace(row, sources=(source, source))], OPENGL, workers=1
    )
    if bad_reference:
        assert result.outcome == "supported" and not result.runtime
        assert "its native probe diverged from the expected output" in result.unrun
        assert "lane 8 wrote 0, expected 1" in result.unrun
    else:
        assert result.runtime == OPENGL
        assert result.outcome == ("wrong" if bad_translation else "supported")
