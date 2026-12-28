"""Two differently offset views of one CUDA local must share storage in a helper."""

import pytest

from tests.test_translator.test_memory_views import TARGETS, _results


@pytest.mark.parametrize("target", TARGETS)
def test_byte_views_of_two_local_halfwords_share_one_word(tmp_path, target):
    source = """#include <stdint.h>
__device__ uint32_t combine(const uint8_t* left, const uint8_t* right, int j) {
    return left[j] + right[j] * 256u;
}
extern "C" __global__ void run(const uint32_t *src, uint32_t *dst) {
    uint16_t aux[2];
    aux[0] = src[0];
    aux[1] = src[1];
    const uint8_t* bytes = (const uint8_t*)aux;
    const uint8_t* high = bytes + 2;
    dst[0] = combine(bytes, high, 0);
    dst[1] = combine(bytes, high, 1);
}
"""
    _, dst = _results(tmp_path, target, source, ".cu", [[0x1234, 0x5678], [0, 0]])
    assert dst == [0x7834, 0x5612]


@pytest.mark.parametrize("target", TARGETS)
def test_aliased_byte_write_is_visible_to_the_second_view_and_caller(tmp_path, target):
    # left[3] and right[0] both name byte four. The other bytes in that word must survive.
    source = """#include <stdint.h>
__device__ uint32_t alter(uint8_t* left, uint8_t* right, int j) {
    left[j] = 0x47u;
    return right[0];
}
extern "C" __global__ void run(const uint32_t *src, uint32_t *dst) {
    uint16_t aux[4];
    aux[0] = src[0];
    aux[1] = src[1];
    aux[2] = src[2];
    aux[3] = src[3];
    uint8_t* bytes = (uint8_t*)aux;
    dst[0] = alter(bytes + 1, bytes + 4, 3);
    dst[1] = aux[2];
    dst[2] = aux[3];
    dst[3] = aux[1];
}
"""
    src = [0x1234, 0x5678, 0x9ABC, 0xDEF0]
    _, dst = _results(tmp_path, target, source, ".cu", [src, [0] * 4])
    assert dst == [0x47, 0x9A47, 0xDEF0, 0x5678]
