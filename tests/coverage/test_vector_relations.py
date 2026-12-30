"""A vector comparison must observe ties, ordered pairs and every component."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, float_predicates, lowering, probes
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

VULKAN = "vulkan-lavapipe"
OPENGL = "opengl-llvmpipe"
_CALLS = [
    ("equal", "cmpeq", np.equal),
    ("notEqual", "cmpne", np.not_equal),
    ("lessThan", "cmplt", np.less),
    ("lessThanEqual", "cmple", np.less_equal),
    ("greaterThan", "cmpgt", np.greater),
    ("greaterThanEqual", "cmpge", np.greater_equal),
]


def _row(language, function, method):
    name, spelling, group = function, "", "vector-relational-functions"
    if language == "rust":
        name, spelling, group = f"Vec3::{method}", f".{method}", "vec3"
    vector = Param(Type("float", (3,)))
    signature = Signature(Type("bool", (3,)), (vector, vector))
    feature = Feature(
        language, "function", name, signature, group, function, spelling=spelling
    )
    return Result(feature, "input", "supported")


@pytest.mark.parametrize("function,method,compare", _CALLS)
@pytest.mark.parametrize("language,runtime", [("glsl", OPENGL), ("rust", VULKAN)])
def test_comparisons_preserve_each_flag_and_exercise_every_ordering(
    language, runtime, function, method, compare
):
    row = _row(language, function, method)
    for dialect in (language, "crossgl"):
        shader = probes.build(row.feature, dialect).source
        assert "outp[i + 64]" in shader and "outp[i + 128]" in shader
    for result, device in (
        (row, runtime),
        (replace(row, direction=PAIR, into="spirv"), VULKAN),
    ):
        data = execution.inputs("fin")
        before = data.copy()
        expected = float_predicates.prepare(
            result, device, ("fin",), (data,), execution.THREADS
        )
        np.testing.assert_array_equal(before[9:], data[9:])
        for axis, flags in enumerate(expected.reshape(3, execution.THREADS)):
            left = data[axis : axis + execution.THREADS]
            right = data[axis + 3 : axis + 3 + execution.THREADS]
            assert (left < right).any() and (left > right).any()
            assert ((left == right) & (left != 0)).any()
            assert (
                (left == 0) & (right == 0) & (np.signbit(left) != np.signbit(right))
            ).any()
            assert (np.nextafter(left, np.float32(np.inf)) == right).any()
            np.testing.assert_array_equal(flags, compare(left, right))


def test_comparison_inputs_require_the_declared_pair_of_triples():
    row = _row("glsl", "lessThan", "cmplt")
    feature = row.feature
    shorter = replace(feature.signature, params=feature.signature.params[:1])
    data = execution.inputs("fin")
    original = data.copy()
    for changed in (
        replace(feature, group="other"),
        replace(feature, signature=shorter),
        replace(feature, counterpart=feature.signature),
        replace(feature, language="hlsl"),
        replace(feature, stage="fragment"),
    ):
        assert not float_predicates.vector_mask(changed)
        assert (
            float_predicates.prepare(
                replace(row, feature=changed),
                VULKAN,
                ("fin",),
                (data,),
                execution.THREADS,
            )
            is None
        )
    short = data[: execution.THREADS + 4]
    assert (
        float_predicates.prepare(row, VULKAN, ("fin",), (short,), execution.THREADS)
        is None
    )
    np.testing.assert_array_equal(original, data)


def test_inclusive_comparison_cannot_replace_a_strict_one(monkeypatch):
    if not lowering.can_lower("glsl"):
        pytest.skip("requires glslangValidator and SPIR-V tools")
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    row = _row("glsl", "lessThan", "cmplt")
    source = probes.build(row.feature, "glsl").source
    inclusive = source.replace("lessThan(", "lessThanEqual(")
    assert source != inclusive
    cases = [
        replace(row, sources=pair)
        for pair in ((source, source), (source, inclusive), (inclusive, inclusive))
    ]
    rows, used = execution.run(cases, VULKAN, workers=1)
    if not used:
        pytest.skip("requires the software Vulkan device")
    good, wrong, invalid = rows
    assert good.outcome == "supported" and good.runtime == VULKAN
    assert wrong.outcome == "wrong" and wrong.runtime == VULKAN
    assert not invalid.runtime and "component x" in invalid.unrun
