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


def test_signed_to_unsigned_round_trip_cannot_narrow_either_cast():
    name = "signed-to-unsigned"
    size = execution.THREADS
    direct = execution.direct_inputs(name, "iin")
    feature = construct_feature("hlsl", name)
    np.testing.assert_array_equal(direct, execution.probe_inputs(feature, "iin"))
    (mixed,), _ = gles_from_opencl._inputs(("iin",), name)
    for values, original in (
        (direct, execution.inputs("iin")),
        (mixed, np.resize(np.arange(16), len(mixed))),
    ):
        assert set(range(16)) <= set(values[:size])
        np.testing.assert_array_equal(values[size:], original[size:])
        signed = values[:size] - 8
        unsigned = signed.astype(np.uint32)
        exact = (unsigned >> 28).astype(np.int32) + unsigned.view(np.int32) + 8
        words = scalar_operators.expected(name, values, size)
        np.testing.assert_array_equal(words.view(np.float32), exact)
        for bits in (8, 16, 24):
            edge = 1 << (bits - 1)
            assert {-edge - 1, edge} <= set(signed)
            narrowed = (signed + edge) % (2 * edge) - edge
            altered = narrowed + 8 + (narrowed < 0) * 15
            assert np.any(altered != exact)

    for language in ("opencl", "gles"):
        feature = construct_feature(language, name)
        expected = scalar_operators.expected(name, mixed, size)
        assert gles_from_opencl._expected(feature, expected)
        for index in range(3, 9):
            damaged = expected.copy()
            damaged[index] ^= np.uint32(1)
            assert not gles_from_opencl._expected(feature, damaged)

    # A unique browser ramp has no spare sample. Keep all 16 original pixels.
    ramp = np.arange(16, dtype=np.int32)
    scalar_operators.seed(name, ramp, len(ramp))
    np.testing.assert_array_equal(ramp, np.arange(16))
    np.testing.assert_array_equal(
        scalar_operators.expected(name, ramp, 16).view(np.float32),
        webgl.scalar_results("operator")[name][::4],
    )


def test_unsigned_float_conversion_preserves_summary_and_observes_every_bit():
    name = "unsigned-float-conversion"
    words = scalar_operators.expected(name, range(16), 16)
    values = words.view(np.float32).reshape(4, 16).T
    np.testing.assert_array_equal(
        values.flatten(), webgl.scalar_results("operator")[name]
    )

    def outputs(k, u, v, back):
        summary = (u >> 24) + (v >> 28) * 512 + int(k * 2.75) * 8192
        summary += 524288 if back >= 2147483648 else 0
        return np.asarray(
            [summary, u & 0xFFFFFF, v & 0xFFFFFFF, back], dtype=np.float32
        ).view(np.uint32)

    for k, expected in enumerate(values.view(np.uint32)):
        u = int(float(k) * 268435456.0)
        v = (u + 2147483648) & 0xFFFFFFFF
        back = float(v)
        np.testing.assert_array_equal(outputs(k, u, v, back), expected)
        # Every low-bit flip and a small change to the exact float escaped
        # the old summary. A shared change cannot cancel across channels.
        for bit in range(32):
            mask = 1 << bit
            for du, dv in ((mask, 0), (0, mask), (mask, mask)):
                damaged = outputs(k, u ^ du, v ^ dv, back)
                assert np.any(damaged != expected)
                if bit < 24:
                    assert damaged[0] == expected[0]
        rounded = outputs(k, u, v, back + 256.0)
        np.testing.assert_array_equal(rounded[:3], expected[:3])
        assert rounded[3] != expected[3]
