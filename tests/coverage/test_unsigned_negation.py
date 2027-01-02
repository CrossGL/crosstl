"""Expose unsigned negations and require every word of the four-block checks."""

import numpy as np
import pytest

from tools.coverage import execution, gles_from_opencl, scalar_operators, webgl

from .construct_grammar import construct_feature

NAME = "unsigned-negation"
MASK = 0xFFFFFFFF


def _observe(b, c, d):
    summary = (b >> 28) + (c >> 28) * 16 + int(d == b) * 256 + (c & 15) * 512
    return summary, b & 0xFFFFFF, c & 0xFFFFFF, (b >> 24) | ((c >> 24) << 8)


def test_all_bits_remain_visible_even_if_both_sides_of_the_equality_change():
    pixels = webgl.scalar_results("operator")[NAME]
    words = scalar_operators.expected(NAME, range(16), 16)
    values = words.view(np.float32).reshape(4, 16).T
    np.testing.assert_array_equal(pixels, values.flatten())
    for n, row in enumerate(values):
        b, c, d = -n & MASK, (-(n + 1) + 5) & MASK, (~n + 1) & MASK
        expected = tuple(row)
        assert expected == _observe(b, c, d)
        original = (15 if n else 0) + (240 if n > 4 else 0) + 256 + (4 - n) % 16 * 512
        assert expected[0] == original
        assert _observe(b, c ^ 16, d)[0] == original
        assert _observe(b ^ 16, c, d ^ 16)[0] == original
        for bit in range(32):
            mask = 1 << bit
            for changed in (
                (b ^ mask, c, d),
                (b, c ^ mask, d),
                (b, c, d ^ mask),
                (b ^ mask, c, d ^ mask),
            ):
                assert _observe(*changed) != expected


@pytest.mark.parametrize("name", [NAME, "unsigned-float-conversion"])
def test_every_block_uses_the_original_inputs_and_is_required_by_the_host(name):
    size = execution.THREADS
    direct = execution.direct_inputs(name, "iin")
    np.testing.assert_array_equal(direct, execution.inputs("iin"))
    (mixed,), _ = gles_from_opencl._inputs(("iin",), name)
    np.testing.assert_array_equal(mixed[:size], np.arange(size) % 16)
    feature = construct_feature("gles", name)
    for samples in (direct, mixed):
        words = scalar_operators.expected(name, samples, size)
        assert words.size == 4 * size
        assert not scalar_operators.mismatch(name, samples, words, size)
        assert scalar_operators.mismatch(name, samples, words[:size], size)
        if samples is mixed:
            assert gles_from_opencl._expected(feature, words)
        for i in range(words.size):
            damaged = words.copy()
            damaged[i] ^= np.uint32(1)
            assert f"word {i}," in scalar_operators.mismatch(
                name, samples, damaged, size
            )
            if samples is mixed:
                assert not gles_from_opencl._expected(feature, damaged)
