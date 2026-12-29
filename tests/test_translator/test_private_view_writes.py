"""Writes to a part of a local variable through a pointer of another type, in targets without such pointers."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void run(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]]) {{
    uint w = in[0]; ushort s = ushort(in[1]); float2 f = float2(in[2]); uint r = 0;
    {body}
    out[0] = w; out[1] = s; out[2] = as_type<uint>(f.x); out[3] = as_type<uint>(f.y); out[4] = r;
}}
"""
_WORDS = [0x44332211, 0x8877, 1]
_ONE = 0x3F800000  # The bits of 1.0f.
_KEPT = [_WORDS[0], _WORDS[1], _ONE, _ONE, 0]

# Name -> (body, the values of the variables that it changes by their index in the output).
WRITES = {
    "the first half": (
        "thread ushort* h = (thread ushort*)&w; h[0] = 0xABCD;",
        {0: 0x4433ABCD},
    ),
    "both halves, then read whole": (
        "thread ushort* h = (thread ushort*)&w; h[0] = s; h[1] = h[0]; r = w >> 8;",
        {0: 0x88778877, 4: 0x887788},
    ),
    "the first byte": ("*(thread uchar*)&w = 7;", {0: 0x44332207}),
    "bytes of a short value": (
        "thread uchar* b = (thread uchar*)&s; b[0] = 0x12; r = s; b[1] = 0x34;",
        {1: 0x3412, 4: 0x8812},
    ),
    "two local pointers in declaration order": (
        "thread ushort* h = (thread ushort*)&w; h[0]++; "
        "thread uchar* b = (thread uchar*)&s; b[1] = uchar(h[0]); h[1] = s; r = w;",
        {0: 0x12772212, 1: 0x1277, 4: 0x12772212},
    ),
    "a signed byte": ("((thread char*)&w)[0] = -2;", {0: 0x443322FE}),
    "compound assignments": (
        "thread ushort* h = (thread ushort*)&w; h[0] += 0xF000; h[1] *= 2;",
        {0: 0x88661211},
    ),
    "steps of halves": (
        "thread ushort* h = (thread ushort*)&w; h[0]++; --h[1];",
        {0: 0x44322212},
    ),
    "the value before a step": (
        "thread ushort* h = (thread ushort*)&w; r = h[0]++; r += uint(--h[1]) << 16;",
        {0: 0x44322212, 4: 0x44322211},
    ),
    "a step that wraps": (
        "thread uchar* b = (thread uchar*)&w; b[0] = 255; r = ++b[0]; r += b[1];",
        {0: 0x44332200, 4: 0x22},
    ),
    "steps of the bits of a float": (
        "thread int* h = (thread int*)&f; h[0]++; h[1] = h[0]++;",
        {2: _ONE + 2, 3: _ONE + 1},
    ),
    "a step in a loop header": (
        "thread ushort* h = (thread ushort*)&w; for (h[0] = 0; h[0] < 5; h[0]++) { r += h[0]; }",
        {0: 0x44330005, 4: 10},
    ),
}


@pytest.mark.parametrize("name", WRITES)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_part_of_a_local_variable_is_written(tmp_path, target, name):
    body, changed = WRITES[name]
    expected = [changed.get(index, value) for index, value in enumerate(_KEPT)]
    buffers = [("I", _WORDS), ("I", [0] * 5)]
    source = _KERNEL.format(body=body)
    _read, written = kernel_values(tmp_path, source, target, buffers, 1)
    assert [hex(v) for v in written] == [hex(v) for v in expected]
