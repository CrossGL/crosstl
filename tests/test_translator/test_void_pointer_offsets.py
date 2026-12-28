"""An implicit conversion to void* preserves the byte address computed before conversion."""

import pytest

from tests.test_translator.test_memory_views import TARGETS, _results

INPUT = [6, 0x2345ABCD, 0x45026789, 0xDEF0]


@pytest.mark.parametrize("target", TARGETS)
def test_void_pointer_local_uses_the_original_element_size(tmp_path, target):
    source = """#include <stdint.h>
extern "C" __global__ void run(const uint32_t* src, uint32_t* dst) {
    const void* p = (const char*)src + src[0];
    dst[0] = *(const uint8_t*)p;
    p = src + 2;
    dst[1] = *(const uint32_t*)p;
    p = (const uint16_t*)src + 5;
    dst[2] = *(const uint8_t*)p;
}
"""
    # The three addresses are at bytes 6, 8 and 10 of the input buffer.
    src, dst = _results(tmp_path, target, source, ".cu", [INPUT, [0] * 3])
    assert src == INPUT
    assert dst == [0x45, 0x45026789, 0x02]


@pytest.mark.parametrize("target", TARGETS)
def test_void_pointer_assignment_keeps_writes_at_the_correct_byte(tmp_path, target):
    source = """#include <stdint.h>
extern "C" __global__ void run(const uint32_t* src, uint32_t* dst) {
    void* out = (char*)dst + src[0];
    *(uint8_t*)out = 0x47u;
    out = dst + 2;
    *(uint32_t*)out = src[1];
}
"""
    initial = [0, 0x87654321, 0, 0]
    src, dst = _results(tmp_path, target, source, ".cu", [INPUT, initial])
    assert src == INPUT
    assert dst == [0, 0x87474321, 0x2345ABCD, 0]
