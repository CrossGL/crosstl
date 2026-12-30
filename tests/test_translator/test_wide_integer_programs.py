"""CUDA programs with 64-bit integers, on targets that have none, against the same arithmetic in Python."""

import pytest

from tools.coverage import validators

from .double_values import values

SOURCE = """
__device__ unsigned hid(unsigned findMSB) { return findMSB + 1; }
__device__ long long i64(long long x) { return x * 3; }
__global__ void k(const long long* a, const int* n, long long* o) {
    int i = blockIdx.x;
    long long x = a[i], y = -1u, z = 3u - 5u;
    x += y;
    long long* p = &x;
    *p ^= z;
    p[0] -= n[i];
    const long long* q = a + (size_t)i;
    o[6 * i] = x;
    o[6 * i + 1] = *q / (n[i] | 1);
    o[6 * i + 2] = (unsigned long long)x >> 3 | hid(n[i]);
    o[6 * i + 3] = __clzll(x) * 100 + __popcll(x);
    o[6 * i + 4] = x > y ? x << n[i] % 32 : y >> 7;
    o[6 * i + 5] = i64(q[0] % 1000003) + (x == z);
}
"""
WIDE = [0, 5, 2**63 - 1, 1234567890123456789, 2**32, 2**40 + 7]
NARROW = [3, 0, 17, 2**31 - 1, 9, 31]


def _signed(value):
    value &= 2**64 - 1
    return value - 2**64 if value >> 63 else value


def _expected(a, n):
    y, z = 2**32 - 1, 2**32 - 2
    x = _signed(_signed(_signed(a + y) ^ z) - n)
    word = x & (2**64 - 1)
    return [
        x,
        a // (n | 1),
        _signed(word >> 3 | (n + 1)),
        (64 - word.bit_length()) * 100 + bin(word).count("1"),
        _signed(x << n % 32) if x > y else y >> 7,
        a % 1000003 * 3 + (x == z),
    ]


@pytest.mark.parametrize("target", ["wgsl", "gles", "metal", "opengl"])
def test_the_values_of_a_program(tmp_path, target):
    if not validators.available("wgsl" if target == "wgsl" else "glsl"):
        pytest.skip("no compiler for the output")
    count = len(WIDE)
    buffers = [("q", WIDE), ("i", NARROW), ("q", [0] * (6 * count))]
    found = values(tmp_path, SOURCE, target, buffers, count, ".cu")[2]
    expected = [item for pair in zip(WIDE, NARROW) for item in _expected(*pair)]
    assert list(found) == expected
