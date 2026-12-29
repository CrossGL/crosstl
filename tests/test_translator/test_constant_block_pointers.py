"""Metal kernels that point into a ``constant T&`` argument with another type, or read all of it as numbers."""

import re
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Item { float2 at; int kind; uint flags; };
struct Args { float a; float b[3]; float4 c; Item items[2]; short s[2]; uchar4 t; half2 h; };
struct Plain { float4 x; float4 y; };

float total(constant float* q, int n) {
    float sum = 0;
    for (int i = 0; i < n; ++i) sum += q[i];
    return sum;
}
uint folded(constant uint* words, uint from, uint count) {
    uint value = 0;
    for (uint i = 0; i < count; ++i) value = value * 31u + words[from + i];
    return value;
}
float through(constant Args& args, int i) { return ((constant float*)&args)[i]; }
float second(constant Plain& plain) { constant float* q = (constant float*)&plain; return q[5]; }

kernel void run(device float* o [[buffer(0)]], constant Args& p [[buffer(1)]], constant Plain& r [[buffer(2)]],
                device uint* w [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    int n = int(o[0]);  // 4
    o[1] = ((constant float*)&p)[n + 1];
    constant float* q = (constant float*)&p;
    o[2] = q[n] + q[1];
    o[3] = total((constant float*)&p, n);
    o[4] = total((constant float*)&p.c, n);
    o[5] = total(p.b, 3);
    o[6] = total(&p.b[1], 2);
    o[7] = total((constant float*)&r, 8);
    o[8] = through(p, n + 2);
    o[9] = second(r);
    constant Item* items = &p.items[0];
    o[10] = items[1].at.y + float(items[1].kind);
    o[11] = float(((constant short*)&p.s[0])[1]);
    o[12] = p.h.y + p.a;
    constant int* kinds = reinterpret_cast<constant int*>(&p.items[1]);
    o[13] = float(kinds[2]);
    q += n;
    o[14] = *q + r.y.w;
    o[15] = float(p.t[2]);
    w[0] = folded((constant uint*)&p, 0u, 18u);
    w[1] = folded(reinterpret_cast<constant uint*>(&r), 2u, 5u);
}
"""
C = [5.0, 6.0, 7.0, 8.0]
ARGS = struct.pack(
    "<f3f4f 2fiI 2fiI 2h4B2e 4x",
    *(1.0, 2.0, 3.0, 4.0),
    *C,
    *(0.5, 1.5, 11, 12),
    *(2.5, 3.5, -13, 14),
    *(-300, 301),
    *(9, 10, 200, 11),
    *(0.25, 0.75),
)
PLAIN = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]


def _words(data):
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def _folded(words):
    value = 0
    for word in words:
        value = (value * 31 + word) & 0xFFFFFFFF
    return value


@pytest.mark.parametrize("target", sorted(set(VALUE_TARGETS) - {"rust"}))
def test_arguments_are_read_as_other_types(tmp_path, target):
    words, plain = _words(ARGS), _words(struct.pack("<8f", *PLAIN))
    buffers = [
        ("f", [4.0] + [0.0] * 15),
        ("I", words),
        ("f", PLAIN),
        ("I", [0, 0]),
    ]
    values, _args, _plain, folded = kernel_values(tmp_path, KERNEL, target, buffers, 1)
    assert list(values) == [
        *(4.0, C[1], C[0] + 2.0, 10.0, sum(C), 9.0, 7.0, sum(PLAIN)),
        *(C[2], 60.0, 3.5 - 13, 301.0, 1.75, -13.0, C[0] + 80.0, 200.0),
    ]
    assert list(folded) == [_folded(words[:18]), _folded(plain[2:7])]


@pytest.mark.parametrize("target", ["metal", "crossgl"])
def test_metal_and_crossgl_keep_the_pointer(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert not re.search(r"uint4 [pr]\[|uvec4 [pr]\[", code)
