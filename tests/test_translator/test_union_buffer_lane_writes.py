"""Neighboring threads can write different members of the same packed union word."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

TARGETS = {
    "vulkan": "OpAtomic",
    "directx": "Interlocked",
    "opengl": "atomic",
    "slang": "Interlocked",
    "wgsl": "atomic",
}
SOURCE = """
#include <cuda_fp16.h>
union Bits {
    unsigned raw;
    unsigned short halves[2];
    signed char bytes[4];
    half values[2];
};
struct Record { Bits a; Bits b; unsigned guard; };
__global__ void update(const unsigned *src, Record *typed, void *out) {
    unsigned i = threadIdx.x;
    Record *views = (Record *)out;
    Bits local;
    local.raw = src[i];
    typed[i / 2].a.halves[i & 1] = (unsigned short)(src[i] >> 16);
    typed[i / 4].b.bytes[i & 3] = (signed char)src[i];
    views[i / 2].a.values[i & 1] = local.values[i & 1];
    views[i / 2].b.values[i & 1] = (half)(float)(int(i) - 7);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "lanes.cu"
    path.write_text(source)
    return crosstl.translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={"threadgroup_size": [32, 1, 1]},
    )


@pytest.mark.parametrize("target", TARGETS)
def test_only_buffer_lanes_need_atomic_updates(tmp_path, target):
    private = """
    union Bits { unsigned word; unsigned short halves[2]; };
    __global__ void local_update(unsigned *out) {
        unsigned i = threadIdx.x;
        Bits b;
        b.word = out[i];
        Bits *alias = &b;
        alias[0].halves[i & 1] = (unsigned short)i;
        out[i] = b.word;
    }
    """
    code = _translate(tmp_path, SOURCE, target)
    local = _translate(tmp_path, private, target)
    for suffix in ("And", "Or"):
        operation = TARGETS[target] + suffix
        assert operation in code
        assert operation not in local


@pytest.mark.parametrize("target", TARGETS)
def test_concurrent_subword_updates_keep_every_lane_and_guard(tmp_path, target):
    # Both halves and all four byte positions are written by distinct threads.
    # An assignment from another half lane must also retain signaling NaN bits.
    patterns = (0x7C01, 0x7C01, 0x8000, 0xFE88, 0, 0xFC01, 1, 0x7C00)
    src = [(patterns[(i + 1) % 8] << 16) | patterns[i % 8] for i in range(32)]
    initial = [0xDEADBEEF] * (16 * 3 + 4)
    typed = bytearray(struct.pack(f"<{len(initial)}I", *initial))
    views = typed.copy()
    for i, value in enumerate(src):
        offset = 12 * (i // 2) + 2 * (i & 1)
        struct.pack_into("<H", typed, offset, value >> 16)
        typed[12 * (i // 4) + 4 + (i & 3)] = value & 255
        bits = (value >> (16 * (i & 1))) & 65535
        struct.pack_into("<H", views, offset, bits)
        struct.pack_into("<e", views, offset + 4, i - 7)

    inputs, records, cast = run_code(
        tmp_path,
        VALUE_TARGETS[target],
        _translate(tmp_path, SOURCE, target),
        [("I", src), ("I", initial), ("I", initial)],
        1,
    )
    assert list(inputs) == src
    assert struct.pack(f"<{len(records)}I", *records) == typed
    assert struct.pack(f"<{len(cast)}I", *cast) == views


@pytest.mark.parametrize("target", ("vulkan", "directx", "opengl"))
def test_a_view_does_not_make_a_read_only_buffer_writable(tmp_path, target):
    source = """
    union Bits { unsigned word; unsigned short halves[2]; };
    __global__ void invalid(const Bits *src) {
        unsigned i = threadIdx.x;
        src[i / 2].halves[i & 1] = (unsigned short)i;
    }
    """
    with pytest.raises(ValueError, match="read-write storage|readonly"):
        _translate(tmp_path, source, target)
