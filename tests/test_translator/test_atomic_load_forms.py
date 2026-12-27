"""Atomic loads and stores on targets that have no such operations, and atomic loads from read-only buffers.

Slang, CUDA and HIP output refused ``atomicLoad`` and ``atomicStore``. GLSL, HLSL, Slang and WGSL output refused a load
from a read-only buffer, ``const device atomic_int*`` in Metal, because their atomic operations need writable memory.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

METAL = """#include <metal_stdlib>
using namespace metal;
kernel void k(const device atomic_int* a [[buffer(0)]], device atomic_uint* b [[buffer(1)]],
              device int* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    int x = atomic_load_explicit(&a[i], memory_order_relaxed);
    atomic_store_explicit(&b[i], uint(x) * 2u, memory_order_relaxed);
    uint y = atomic_load_explicit(&b[i], memory_order_relaxed);
    if (atomic_load_explicit(&a[i], memory_order_relaxed) > 20) {
        out[i] = int(y) + atomic_load_explicit(&a[0], memory_order_relaxed);
    } else {
        out[i] = -int(y);
    }
}
"""
GROUP = """#include <metal_stdlib>
using namespace metal;
kernel void k(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]],
              uint lid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint total;
    if (lid == 0) atomic_store_explicit(&total, 5, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&total, lid + 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = atomic_load_explicit(&total, memory_order_relaxed);
}
"""
# Each target with the name that the coverage tools use for it.
TARGETS = {
    "slang": "slang",
    "wgsl": "wgsl",
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
}


def translate(tmp_path, source, target, name="kernel.metal"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _binary(tmp_path, target, code):
    name = TARGETS[target]
    if not (
        validators.available(name)
        and validators.command("spirv-as")
        and validators.command("spirv-dis")
    ):
        pytest.skip(f"the {target} tools are not available")
    assembly = code if target == "vulkan" else execution.as_spirv(name, code)
    assert assembly, code
    text, binary = tmp_path / "kernel.spvasm", tmp_path / "kernel.spv"
    text.write_text(assembly, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    return binary


@pytest.mark.parametrize("target", TARGETS)
def test_loads_and_stores_give_the_values_of_the_buffers(tmp_path, target):
    code = translate(tmp_path, METAL, target)
    assert "atomicLoad(&a" not in code and "atomicOr(a" not in code
    a = [10, 20, 30, 40]
    results = run_compute(
        tmp_path,
        _binary(tmp_path, target, code),
        [("i", a), ("I", [0] * 4), ("i", [0] * 4)],
    )
    assert list(results[1]) == [20, 40, 60, 80]
    assert list(results[2]) == [-20, -40, 70, 90]


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_cuda_and_hip_load_and_store_with_the_operations_they_have(tmp_path, target):
    code = re.sub(r"\s+", " ", translate(tmp_path, METAL, target))
    index = r"\[\(blockIdx\.x \* blockDim\.x \+ threadIdx\.x\)\]"
    word = r"(?:uint|static_cast<unsigned int>)\(x\)"
    assert re.search(rf"int x = a{index};", code)
    assert re.search(rf"atomicExch\(&b{index}, \(?{word} \* 2u\)?\);", code)
    assert re.search(rf"y = atomicOr\(&b{index}, 0u\);", code)


def test_slang_loads_and_stores_threadgroup_memory(tmp_path):
    code = translate(tmp_path, GROUP, "slang")
    assert re.search(r"InterlockedExchange\(total, 5u?\);", code)
    assert re.search(r"InterlockedOr\(total, 0u, (\w+)\);", code)


def test_a_float_is_loaded_by_adding_negative_zero(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void k(device atomic_float* a [[buffer(0)]], device float* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    out[i] = atomic_load_explicit(&a[i], memory_order_relaxed);
}
"""
    code = translate(tmp_path, source, "cuda")
    assert re.search(r"atomicAdd\(&a\[[^;]*\], \(?-0\.0f?\)?\)", code)


def test_a_function_of_the_program_named_like_the_operation_stays(tmp_path):
    source = """shader s {
    struct B { uint data[]; };
    B b @glsl_buffer_block(std430) @binding(0);
    uint atomicLoad(uint x) { return x + 1u; }
    compute {
        layout(local_size_x = 1) in;
        void main() { b.data[1] = atomicLoad(b.data[0]); }
    }
}
"""
    code = translate(tmp_path, source, "slang", "shader.cgl")
    assert "atomicLoad" in code and "InterlockedOr" not in code
