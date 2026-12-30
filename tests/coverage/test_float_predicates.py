"""Classification probes must produce both mask values on the measured device."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner as harness
from tools.coverage import execution, float_predicates, lowering, probes, semantic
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
def test_row_and_pair_read_each_component_of_each_invocation(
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
        if name == "isnormal":
            truth_values = np.isfinite(data) & (
                np.abs(data) >= np.finfo(np.float32).tiny
            )
        elif "finite" in name:
            truth_values = np.isfinite(data)
        elif "inf" in name.lower():
            truth_values = np.isinf(data)
        else:
            truth_values = np.isnan(data)
        masks = expected.reshape(width, execution.THREADS)
        for component, values in enumerate(masks):
            np.testing.assert_array_equal(
                values, truth_values[component : component + execution.THREADS]
            )
        output = np.full(
            execution.THREADS * execution.WORDS, execution._UNWRITTEN, np.uint32
        )
        output[: len(expected)] = expected
        output[len(expected) - 1] ^= 1
        ok, detail = float_predicates.check_native(
            expected, output, execution._UNWRITTEN, execution.THREADS, execution.WORDS
        )
        assert not ok and "lane 63" in detail["reason"]
        assert f"component {'xyz'[width-1]}" in detail["reason"]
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


@pytest.mark.parametrize(
    "language,name,width",
    [
        ("glsl", "isnan", 3),
        ("gles", "isnan", 3),
        ("hlsl", "isinf", 2),
        ("slang", "isfinite", 2),
        ("rust", "Vec3::is_nan_mask", 3),
        ("spirv", "OpIsInf", 3),
    ],
)
def test_compute_probes_keep_one_block_for_each_flag(language, name, width):
    feature = _probe(language, name, width).feature
    if language == "spirv":
        # spirv_input builds the instruction via GLSL before disassembling.
        feature = replace(
            feature,
            group="core-relational-and-logical",
            spelling="isinf",
            crossgl="isinf",
        )
        native = replace(feature, language="glsl")
    elif language == "rust":
        feature = replace(feature, spelling=".is_nan_mask", crossgl="isnan")
        native = feature
    elif language == "gles":
        native = feature = replace(feature, group="common-functions")
    else:
        native = feature
    for source, dialect in ((native, native.language), (feature, "crossgl")):
        shader = probes.build(source, dialect).source
        baseline = probes.build(source, dialect, baseline=True).source
        stores = [line for line in shader.splitlines() if "outp[i" in line]
        neutral = [line.strip() for line in baseline.splitlines() if "outp[i" in line]
        assert len(stores) == width
        assert len(neutral) == width
        for component, line in enumerate(stores):
            suffix = "u" if dialect == "gles" else ""
            offset = f" + {execution.THREADS * component}{suffix}" if component else ""
            assert f"outp[i{offset}]" in line and f"r.{'xyz'[component]}" in line
            assert neutral[component] == f"outp[i{offset}] = 0;"


@pytest.mark.parametrize(
    "language,name,width,operation",
    [
        ("glsl", "isnan", 3, "OpIsNan"),
        ("hlsl", "isinf", 2, "OpIsInf"),
        ("slang", "isnan", 2, "OpIsNan"),
    ],
)
def test_writing_every_flag_preserves_the_spirv_operation(
    language, name, width, operation
):
    if not lowering.can_lower(language):
        pytest.skip(f"requires the {language} compiler and spirv-dis")
    feature = _probe(language, name, width).feature
    assert semantic.lower(feature) == (operation, "")


def test_only_the_known_mask_layout_gains_component_stores():
    feature = _probe("glsl", "isnan", 3).feature
    for other in (
        replace(feature, counterpart=feature.signature),
        replace(feature, name="isfinite"),
        _probe("glsl", "isnan", 2).feature,
        replace(feature, name="OpIsNan", spelling="isnan", group="other"),
    ):
        assert "outp[i +" not in probes.build(other, "glsl").source
        assert "outp[i +" not in probes.build(other, "glsl", baseline=True).source
    fragment = replace(feature, stage="fragment")
    assert "outp[i +" not in probes.build(fragment, "glsl", uniforms=True).source


def test_incomplete_or_mistyped_input_never_supplies_a_mask_reference():
    row = _probe("glsl", "isnan", 3)
    data = execution.inputs("fin")
    for invalid in (data[: execution.THREADS + 1], data.view(np.uint32), data[:, None]):
        before = invalid.copy()
        assert (
            float_predicates.prepare(
                row, VULKAN, ("fin",), (invalid,), execution.THREADS
            )
            is None
        )
        np.testing.assert_array_equal(invalid, before)


def test_native_readback_checks_unwritten_lanes_and_the_unused_tail():
    expected = np.array([0, 1], np.uint32)
    output = np.array([0, 1, execution._UNWRITTEN, execution._UNWRITTEN], np.uint32)

    def check(words):
        return float_predicates.check_native(
            expected, words, execution._UNWRITTEN, 2, 2
        )

    assert check(output) == (True, {})
    for bad in (
        output[:1],
        output[:2],
        output[:-1],
        output.view(np.int32),
        output[:, None],
    ):
        assert not check(bad)[0]
    output[-1] = 0
    assert not check(output)[0]


def test_vulkan_checks_the_final_component_even_when_both_shaders_agree(monkeypatch):
    if not lowering.can_lower("glsl"):
        pytest.skip("requires glslangValidator and SPIR-V tools")
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    row = _probe("glsl", "isnan", 3)
    source = probes.build(row.feature, "glsl").source
    changed = source.replace("isnan(a0);", "isnan(a0); r.z = !r.z;")
    assert changed != source
    cases = [
        replace(row, sources=both)
        for both in ((source, source), (source, changed), (changed, changed))
    ]
    rows, used = execution.run(cases, VULKAN, workers=1)
    if not used:
        pytest.skip("requires the software Vulkan device")
    good, wrong, invalid = rows
    assert good.outcome == "supported" and good.runtime == VULKAN
    assert wrong.outcome == "wrong" and wrong.runtime == VULKAN
    assert invalid.outcome == "supported" and not invalid.runtime
    assert "native classification at lane 0" in invalid.unrun
    assert "component z" in invalid.unrun


@pytest.mark.parametrize(
    "bad_reference,bad_translation",
    [(False, False), (True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("damaged_axis", (0, 1, 2))
def test_a_constant_reference_cannot_certify_a_constant_translation(
    monkeypatch, bad_reference, bad_translation, damaged_axis
):
    row = _probe("glsl", "isnan", 3)
    source = probes.build(row.feature, "glsl").source
    fake_harness(monkeypatch, "preserved", 0, OPENGL)

    def run(cases, *args, **kwargs):
        for case in cases:
            native = case.id.endswith("-native")
            output = np.full(case.out_count, execution._UNWRITTEN, np.uint32)
            broken = bad_reference if native else bad_translation
            for axis in range(3):
                start = axis * case.threads
                output[start : start + case.threads] = (
                    0
                    if broken and axis == damaged_axis
                    else np.isnan(case.inputs[0][axis : axis + case.threads])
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
        assert f"lane {8-damaged_axis} wrote 0, expected 1" in result.unrun
        if damaged_axis:
            assert f"component {'xyz'[damaged_axis]}" in result.unrun
    else:
        assert result.runtime == OPENGL
        assert result.outcome == ("wrong" if bad_translation else "supported")
