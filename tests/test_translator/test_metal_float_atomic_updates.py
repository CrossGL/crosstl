"""GLSL's atomic minimum, maximum and threadgroup addition of a ``float`` in Metal, which has no such functions."""

import re
import struct

import crosstl
from tests.test_translator.test_memory_views import _results

SOURCE = """#version 460
#extension GL_EXT_shader_atomic_float : require
#extension GL_EXT_shader_atomic_float2 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { float lowest; float highest; float rest[]; };
layout(std430, binding = 1) buffer Old { float old[]; };
shared float total;
void main() {
    old[0] = atomicMin(lowest, rest[0]);
    old[1] = atomicMax(highest, rest[0]);
    atomicMax(highest, rest[1]);
    old[2] = atomicExchange(total, 1.5);
    old[2] = atomicAdd(total, 2.0);
    atomicMin(total, 3.0);
    old[3] = atomicMax(total, 8.0) + total;
    old[4] = atomicExchange(rest[1], 9.0);
}
"""


def _words(*values):
    return list(
        struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    )


def _metal(tmp_path, source=SOURCE, suffix=".comp"):
    path = tmp_path / f"k{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal")


def test_metal_exchanges_the_word(tmp_path):
    text = re.sub(r"\s+", " ", _metal(tmp_path))
    for helper in (
        "device_atomic_min",
        "device_atomic_max",
        "threadgroup_atomic_add",
        "threadgroup_atomic_min",
        "threadgroup_atomic_max",
    ):
        assert text.count(f"static float __crossgl_{helper}_float(") == 1
    assert "threadgroup atomic_float" not in text
    assert re.search(
        r"min\(as_type<float>\(word\), value\)\), "
        r"memory_order_relaxed, memory_order_relaxed\)\) \{ \}",
        text,
    )


def test_metal_keeps_the_addition_in_device_memory(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void k(device atomic_float* sums [[buffer(0)]], threadgroup atomic_float* parts [[threadgroup(0)]],
              uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&sums[i], atomic_fetch_add_explicit(&parts[i], 1.0f, memory_order_relaxed),
                              memory_order_relaxed);
}
"""
    text = re.sub(r"\s+", " ", _metal(tmp_path, source, ".metal"))
    assert re.search(
        r"atomic_fetch_add_explicit\( ?reinterpret_cast<device atomic_float ?\*>", text
    )
    assert "__crossgl_threadgroup_atomic_add_float(&parts[i], 1.0)" in text
    assert "device_atomic_add" not in text


def test_values(tmp_path):
    """The Metal output, read again and run as SPIR-V, computes what GLSL's functions do."""
    values, old = _results(
        tmp_path,
        "vulkan",
        _metal(tmp_path),
        ".metal",
        [_words(4, -1, 2, 7), [0] * 5],
    )
    assert values == _words(2, 7, 2, 9)
    assert old == _words(4, -1, 1.5, 11, 7)
