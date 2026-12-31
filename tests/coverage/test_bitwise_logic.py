"""Require a separate witness for each intermediate of the bitwise probe."""

import numpy as np

from tools.coverage import execution, gles_from_opencl, scalar_operators, webgl

from .construct_grammar import construct_feature

NAME = "bitwise-logic"


def _values(n):
    masked, flipped = n & 6, n ^ 5
    combined = masked | flipped
    return combined + ~n, masked, flipped, combined


def test_the_original_result_cannot_detect_a_missing_mask_bit_or_paired_changes():
    for n in range(16):
        original, masked, flipped, combined = _values(n)
        assert ((n & 4) | flipped) + ~n == original
        assert (masked | (flipped ^ 8)) + ~(n ^ 8) == original
        assert scalar_operators.bitwise_values(n) == (
            original,
            masked,
            flipped,
            combined,
        )
    pixels = webgl.scalar_results("operator")[NAME]
    np.testing.assert_array_equal(
        pixels, np.array([_values(n) for n in range(16)]).flatten()
    )


def test_high_operands_preserve_distinct_samples_and_every_word_is_observed():
    size = execution.THREADS
    data = execution.direct_inputs(NAME, "iin")
    original = execution.inputs("iin")
    witnesses = {
        1 << 23,
        -(1 << 23),
        (1 << 23) - 1,
        6 - (1 << 23),
    }
    assert set(data[:size]) == set(original[:size]) | witnesses
    np.testing.assert_array_equal(data[size:], original[size:])
    samples = np.arange(size, dtype=np.int32)
    scalar_operators.seed(NAME, samples, size)
    np.testing.assert_array_equal(samples, np.arange(size))

    (mixed,), _ = gles_from_opencl._inputs(("iin",), NAME)
    assert set(mixed[:size]) == set(range(16)) | witnesses
    feature = construct_feature("gles", NAME)
    for inputs in (data, mixed):
        words = scalar_operators.expected(NAME, inputs, size)
        values = words.view(np.float32).reshape(4, size).T
        for n, row in zip(inputs[:size], values):
            assert tuple(row) == _values(int(n))
            assert int(row[0]) - int(row[3]) == ~int(n)
        if inputs is mixed:
            assert gles_from_opencl._expected(feature, words)
        for i in range(4 * size):
            damaged = words.copy()
            damaged[i] ^= np.uint32(1)
            assert f"word {i}," in scalar_operators.mismatch(
                NAME, inputs, damaged, size
            )
