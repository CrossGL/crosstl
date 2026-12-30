"""Expose signed division and the upper quotient bits through an exact float output."""

import numpy as np

from tools.coverage import execution, gles_from_opencl, scalar_operators

from .construct_grammar import construct_feature


def test_the_high_dividend_replaces_only_a_duplicate_and_keeps_each_nominal_result():
    f = construct_feature("hlsl", "unsigned-division")
    original = execution.inputs("iin")
    values = execution.probe_inputs(f, "iin")
    np.testing.assert_array_equal(np.flatnonzero(values != original), [3])
    assert original[3] == original[4]
    assert values[3] == original[3] - 256
    np.testing.assert_array_equal(execution.direct_inputs(f.name, "iin"), values)
    for k in range(16):
        q, r = (k + 7) // 3, (k + 7) % 5
        high = 0xFFFFFF00 + k + 7
        assert high // 3 == q + 0x55555500 and high % 5 == r
        expected = q + r + 16
        assert ((high // 3) ^ 0x55555510) + r == expected
        assert expected == scalar_operators.value(f.name, k - 256)
        for bit in range(32):
            altered = (high // 3 ^ (1 << bit)) ^ 0x55555510
            assert np.float32(altered + r) != np.float32(expected)

    active = original[: execution.THREADS]
    assert set(active) < set(values[: execution.THREADS])
    nominal = ((active + 7) // 3 + (active + 7) % 5).astype(np.float32)
    actual = scalar_operators.expected(f.name, values, execution.THREADS)
    assert set(nominal) <= set(actual.view(np.float32))
    nominal[3] += 16
    np.testing.assert_array_equal(actual, nominal.view(np.uint32))


def test_preserve_every_unrepeated_sample_and_ignore_the_unused_tail():
    for threads in range(4):
        short = np.zeros(threads + 2, np.int32)
        scalar_operators.seed("unsigned-division", short, threads)
        assert not np.any(short)
    ramp = np.tile(np.arange(16, dtype=np.int32), 2)
    expected = ramp.copy()
    scalar_operators.seed("unsigned-division", ramp, 16)
    np.testing.assert_array_equal(ramp, expected)
    (ordered,), _ = gles_from_opencl._inputs(("iin",), "unsigned-division")
    assert ordered[3] == 3 - 256 and ordered[19] == 3
    actual = scalar_operators.expected("unsigned-division", ordered, execution.THREADS)
    small = np.resize(expected, execution.THREADS) + 7
    result = small // 3 + small % 5
    result[3] += 16
    np.testing.assert_array_equal(actual.view(np.float32), result)
    for lang in ("opencl", "gles"):
        f = construct_feature(lang, "unsigned-division")
        np.testing.assert_array_equal(gles_from_opencl.scalar_words(f), actual)
        assert gles_from_opencl._expected(f, actual)
        wrong = actual.copy()
        wrong[3] = wrong[19]
        assert not gles_from_opencl._expected(f, wrong)
