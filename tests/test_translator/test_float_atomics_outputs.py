"""Atomics on floats: SPIR-V's and Slang's own instructions, and compare-exchange loops in WGSL."""

import re
import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

GLSL = """#version 460
#extension GL_EXT_shader_atomic_float : require
#extension GL_EXT_shader_atomic_float2 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer F { float f[]; };
layout(std430, binding = 1) buffer O { float o[]; };
shared float g;
void main() {
    o[0] = atomicAdd(f[0], 1.5) + 0.25;
    o[1] = atomicMin(f[1], -3.0);
    o[2] = atomicMax(f[2], 9.0) * 2.0;
    o[3] = atomicExchange(f[3], 6.0);
    atomicAdd(f[int(o[3]) - 4], 0.5);
    g = 2.0;
    atomicAdd(g, 1.0);
    o[4] = atomicMax(g, 8.0) + atomicExchange(g, 4.0);
    o[5] = g + f[0];
}
"""


def _words(*values):
    return list(
        struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    )


@pytest.mark.parametrize("target", ["vulkan", "slang", "wgsl"])
def test_float_atomics_update_memory_and_return_what_they_found(tmp_path, target):
    memory, found = _results(
        tmp_path, target, GLSL, ".comp", [_words(1, 2, 3, 4), _words(*[0] * 6)]
    )
    assert memory == _words(3.0, -3.0, 9.0, 6.0)
    assert found == _words(1.25, 2.0, 6.0, 4.0, 11.0, 7.0)


def test_metal_float_atomics_become_loops_on_words_in_wgsl(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device atomic_float* a [[buffer(0)]], device float* o [[buffer(1)]]) {
    float expected = 9.0f;
    o[0] = atomic_fetch_sub_explicit(&a[0], 0.25f, memory_order_relaxed);
    bool done = atomic_compare_exchange_weak_explicit(&a[1], &expected, 5.0f, memory_order_relaxed, memory_order_relaxed);
    o[1] = done ? 0.0f : expected;
    atomic_store_explicit(&a[2], 7.0f, memory_order_relaxed);
    o[2] = atomic_load_explicit(&a[2], memory_order_relaxed);
}
"""
    memory, found = _results(
        tmp_path, "wgsl", source, ".metal", [_words(1, 2, 3), _words(0, 0, 0)]
    )
    assert memory == _words(0.75, 2, 7)
    assert found == _words(1, 2, 7)


def test_spirv_declares_the_capability_of_each_float_atomic(tmp_path):
    path = tmp_path / "kernel.comp"
    path.write_text(GLSL)
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    for name in ("AtomicFloat32AddEXT", "AtomicFloat32MinMaxEXT"):
        assert f"OpCapability {name}" in code
    assert 'OpExtension "SPV_EXT_shader_atomic_float_min_max"' in code
    assert len(re.findall("= OpAtomicFAddEXT", code)) == 3


def test_a_bitwise_atomic_on_a_float_is_refused_in_wgsl(tmp_path):
    path = tmp_path / "kernel.cgl"
    path.write_text(
        "shader S { RWStructuredBuffer<float> f @binding(0);\n"
        "compute { void main() { atomicOr(f[0], 1.0); } } }"
    )
    with pytest.raises(Exception, match="has no meaning on the float"):
        crosstl.translate(str(path), backend="wgsl", format_output=False)


def test_exchange_float_values_without_add_or_minmax(tmp_path):
    # Exchange needs float atomics enabled on the Vulkan device even
    # without an AtomicFloat32AddEXT or AtomicFloat32MinMaxEXT capability.
    source = """#version 460
#extension GL_EXT_shader_atomic_float : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer F { float data[]; };
shared float scratch;
void main() {
    scratch = -0.25;
    data[1] = atomicExchange(data[0], 5.5);
    data[2] = atomicExchange(scratch, data[1]);
    data[3] = scratch;
}
"""
    (memory,) = _results(tmp_path, "vulkan", source, ".comp", [_words(-1.5, 0, 0, 0)])
    assert memory == _words(5.5, -1.5, -0.25, -1.5)
