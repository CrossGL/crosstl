"""Check the two observable components of a matrix-vector product."""

import struct
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, gles_compute, probes, rounded_sums
from tools.coverage.model import Result, Signature, Type

from .construct_grammar import construct_feature


def _reference(inputs):
    return rounded_sums.reference(
        rounded_sums.MATRIX,
        (inputs,),
        execution.THREADS,
        execution.THREADS * execution.WORDS,
        execution._UNWRITTEN,
        native=("hlsl source", "lowered shader"),
    )


def test_each_second_component_may_round_once_or_twice():
    def rounded(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    inputs = execution.inputs("fin")
    ref = _reference(inputs)
    actual = np.full_like(ref.fused, execution._UNWRITTEN)
    for i, value in enumerate(inputs[: execution.THREADS]):
        f = float(value)
        product = rounded(f + 2 * f)
        assert product == rounded(3 * f)
        actual.view(np.float32)[i] = rounded(1 + (product if i % 2 else 3 * f))
    assert ref.check(actual) == (True, {})
    # There is a third, invalid result *between* the two valid words.
    for allowed in (0xBE4475B0, 0xBE4475B2):
        actual[56] = allowed
        assert ref.check(actual) == (True, {})
    actual[56] = 0xBE4475B1
    ok, detail = ref.check(actual)
    assert not ok
    assert "at word 56, expected 0xbe4475b2 or 0xbe4475b0" in detail["reason"]
    assert "matrix-vector products, reference " in detail["reason"]


def test_a_bad_first_component_is_visible_for_every_input():
    ref = _reference(execution.inputs("fin"))
    for baseline in (ref.fused[: execution.THREADS], ref.separate):
        actual = ref.fused.copy()
        actual[: execution.THREADS] = baseline
        for i in range(execution.THREADS):
            actual.view(np.float32)[i] = 32.0
            assert not ref.check(actual)[0]
            assert execution.difference(
                baseline, actual[: execution.THREADS], within=execution._ROUNDING
            )
            actual[i] = baseline[i]
        assert ref.check(actual)[0]
        assert not ref.check(actual[:-1])[0]
        assert not ref.check(actual.view(np.float32))[0]
        actual[execution.THREADS] ^= np.uint32(1)
        assert "untouched padding" in ref.check(actual)[1]["reason"]


def test_product_reference_is_scoped_to_the_exact_probe():
    feature = construct_feature("hlsl", rounded_sums.MATRIX)
    assert rounded_sums.accepts(feature)
    for changes in (
        dict(stage="fragment"),
        dict(category="type"),
        dict(target="vulkan"),
        dict(signature=Signature(Type("bool"), ())),
        dict(counterpart=Signature(Type("bool"), ())),
        dict(extension="other"),
    ):
        assert not rounded_sums.accepts(replace(feature, **changes))
    values = execution.inputs("fin")
    for invalid in (values[:1], values.astype(np.float64), values[:, None]):
        assert _reference(invalid) is None


@pytest.mark.parametrize("binding", ["fin", "outp"])
def test_es_product_requires_float_storage(binding):
    feature = construct_feature("gles", rounded_sums.MATRIX)
    source = probes.build(feature, "gles").source
    row = Result(feature, "output", "supported", sources=(source, source))
    assert gles_compute.accepts(row)
    changed = source.replace(f"float {binding}", f"uint {binding}")
    assert changed != source
    assert not gles_compute.accepts(replace(row, sources=(changed, changed)))


@pytest.mark.parametrize("invalid", [np.nan, -np.inf, 4.1, -4.1, 1e-40])
def test_product_reference_declines_unverified_inputs(invalid):
    inputs = execution.inputs("fin")
    inputs[execution.THREADS - 1] = invalid
    assert _reference(inputs) is None
