"""Exercise both high and low operands without rounding the combined answer."""

import numpy as np

from tools.coverage import execution, gles_from_opencl, scalar_operators, webgl

from .construct_grammar import construct_feature

NAME = "unsigned-shift"


def test_shift_witnesses_preserve_every_distinct_active_operand_and_the_guard():
    size = execution.THREADS
    baseline = execution.inputs("iin")
    native = execution.direct_inputs(NAME, "iin")
    feature = construct_feature("hlsl", NAME)
    np.testing.assert_array_equal(native, execution.probe_inputs(feature, "iin"))
    (mixed,), _ = gles_from_opencl._inputs(("iin",), NAME)
    for values, original in (
        (native, baseline),
        (mixed, np.resize(np.arange(16), len(mixed))),
    ):
        assert set(original[:size]) <= set(values[:size])
        np.testing.assert_array_equal(values[size:], original[size:])
        expected = scalar_operators.expected(NAME, values, size).view(np.float32)
        words = values[:size].astype(np.uint32)
        right = (words | 0x80000000) >> 28
        left = words << 3
        assert set(right) == {8, 10, 12, 14}
        assert max(left + right) == 2**24
        np.testing.assert_array_equal(expected.astype(np.uint32), left + right)

    for language in ("opencl", "gles"):
        feature = construct_feature(language, NAME)
        actual = scalar_operators.expected(NAME, mixed, size)
        assert gles_from_opencl._expected(feature, actual)
        for index in (3, 4, 5, 6):
            wrong = actual.copy()
            wrong[index] ^= np.uint32(1)
            assert not gles_from_opencl._expected(feature, wrong)


def test_unique_shift_operands_are_not_replaced_by_inactive_duplicates():
    ramp = np.tile(np.arange(16, dtype=np.int32), 2)
    for size in range(17):
        actual = ramp.copy()
        scalar_operators.seed(NAME, actual, size)
        np.testing.assert_array_equal(actual, ramp)
    expected = scalar_operators.expected(NAME, ramp, 16).view(np.float32)
    np.testing.assert_array_equal(expected, webgl.scalar_results("operator")[NAME][::4])
