"""Read all 96 unsigned result bits through four exact binary32 values."""

import numpy as np
import pytest

from tools.coverage import (
    execution,
    gles_from_opencl,
    opencl_compute,
    opencl_from_gles,
    probes,
    runner,
    scalar_operators,
    webgl,
)

from .construct_grammar import construct_feature

NAME = "unsigned-wraparound"


def _decode(values):
    first, product, difference, high = map(int, values)
    return (
        (first & 15) | ((first >> 12) << 4) | ((high & 65535) << 16),
        product | (((high >> 16) & 15) << 24) | (((first >> 4) & 15) << 28),
        difference | ((high >> 20) << 24) | (((first >> 8) & 15) << 28),
    )


def test_every_bit_of_each_operation_survives_the_float_readback():
    pixels = webgl.scalar_results("operator")[NAME]
    words = scalar_operators.expected(NAME, range(16), 16)
    samples = words.view(np.float32).reshape(4, 16).T
    np.testing.assert_array_equal(samples.flatten(), pixels)
    for k, sample in enumerate(samples):
        words = k, k * 2654435761 & 0xFFFFFFFF, k - 16 & 0xFFFFFFFF
        assert _decode(sample) == words
        assert sample[0] == k + (words[1] >> 28) * 16 + 3840
        seen = set()
        for channel in range(4):
            for bit in range(24):
                changed = sample.copy()
                changed[channel] = int(sample[channel]) ^ (1 << bit)
                seen.add(tuple(a ^ b for a, b in zip(words, _decode(changed))))
        assert seen == {
            tuple(1 << bit if slot == word else 0 for slot in range(3))
            for word in range(3)
            for bit in range(32)
        }


def test_opposite_errors_cannot_cancel_even_when_both_shaders_agree():
    size = execution.THREADS
    assert size == 64
    (inputs,), initial = gles_from_opencl._inputs(("iin",), NAME)
    values, _, active, _ = scalar_operators.reference(
        NAME, inputs, size, execution.WORDS, execution._UNWRITTEN
    )
    assert active == 4 * size == len(initial) - opencl_compute._GUARD_WORDS
    assert np.all(values[active:] == execution._UNWRITTEN)
    result = values[:active]
    feature = construct_feature("gles", NAME)
    assert gles_from_opencl._expected(feature, result)
    assert not scalar_operators.mismatch(NAME, inputs, result, size)
    for i in (0, size - 1):
        wrong = result.copy()
        wrong.view(np.float32)[size + i] += 1
        wrong.view(np.float32)[2 * size + i] -= 1
        assert not gles_from_opencl._expected(feature, wrong)
        assert f"word {size + i}," in scalar_operators.mismatch(
            NAME, inputs, wrong, size
        )


@pytest.mark.parametrize(
    "name", [NAME, "bitwise-logic", "unsigned-negation", "unsigned-float-conversion"]
)
def test_only_the_four_disjoint_blocks_can_be_launched_on_pocl(name):
    native = probes.build(construct_feature("opencl", name), "opencl").source
    assert opencl_compute._interface(native, name=name) == (("iin",), "float")
    assert not opencl_compute._interface(native)
    es = probes.build(construct_feature("gles", name), "gles")
    translated = runner.translate(
        es.source, es.suffix, "opencl", runner.INPUT_BACKENDS["gles"]
    )
    assert opencl_from_gles._bounded(translated, ["iin"], name)
    assert not opencl_from_gles._bounded(translated, ["iin"])
    for invalid in ("1u", "63u", "65u", "256u", "i"):
        for source, output in ((native, "outp"), (translated, "b1")):
            bad = source.replace("i + 64u", f"i + {invalid}")
            assert bad != source
            if output == "outp":
                assert not opencl_compute._interface(bad, name=name)
            else:
                assert not opencl_from_gles._bounded(bad, ["iin"], name)
    for bad in ("iin[i + 64u]", "&outp[i + 64u]", "outp[i + 65u]"):
        body = scalar_operators.block_stores(f"    {bad} = 1.0;", name)
        assert not gles_from_opencl._per_invocation(body)
