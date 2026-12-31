"""Keep both integer casts distinguishable without relying on rounding."""

import numpy as np

from tools.coverage import execution, gles_from_opencl, scalar_operators, webgl

from .construct_grammar import construct_feature

NAME = "integer-to-float"


def test_conversion_witnesses_are_exact_and_preserve_existing_distinct_inputs():
    size = execution.THREADS
    native = execution.direct_inputs(NAME, "iin")
    feature = construct_feature("hlsl", NAME)
    np.testing.assert_array_equal(native, execution.probe_inputs(feature, "iin"))
    (mixed,), _ = gles_from_opencl._inputs(("iin",), NAME)
    for inputs, baseline in (
        (native, execution.inputs("iin")),
        (mixed, np.resize(np.arange(16), len(mixed))),
    ):
        active = inputs[:size]
        assert set(baseline[:size]) <= set(active)
        np.testing.assert_array_equal(inputs[size:], baseline[size:])
        offset = np.where(active < 0, 0, 8)
        signed = active - offset
        unsigned = active.astype(np.uint32)
        exact = signed * 0.5 + unsigned
        for values in (signed, unsigned, exact):
            np.testing.assert_array_equal(values, values.astype(np.float32))
        words = scalar_operators.expected(NAME, inputs, size)
        np.testing.assert_array_equal(words.view(np.float32), exact)
        assert list(words[3:5]) == [0x4F7FFFFD, 0x4F200000]
        assert set(unsigned[3:5]) == {0xFFFFFE00, 0xC0000000}

    for language in ("opencl", "gles"):
        feature = construct_feature(language, NAME)
        expected = scalar_operators.expected(NAME, mixed, size)
        assert gles_from_opencl._expected(feature, expected)
        for index in (0, 3, 4, size - 1):
            damaged = expected.copy()
            damaged[index] ^= np.uint32(1)
            assert not gles_from_opencl._expected(feature, damaged)


def test_short_unique_cast_operands_still_match_the_browser_reference():
    ramp = np.tile(np.arange(16, dtype=np.int32), 2)
    for count in range(17):
        actual = ramp.copy()
        scalar_operators.seed(NAME, actual, count)
        np.testing.assert_array_equal(actual, ramp)
    low = scalar_operators.expected(NAME, ramp, 16).view(np.float32)
    np.testing.assert_array_equal(low, webgl.scalar_results("operator")[NAME][::4])
