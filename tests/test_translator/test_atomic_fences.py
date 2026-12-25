"""Metal's fences and weak exchanges in Rust, Mojo and OpenCL C output."""

import pytest

import crosstl

KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device atomic_int* total [[buffer(0)]], threadgroup int* tile [[threadgroup(0)]],
                  uint i [[thread_position_in_grid]]) {
    %s
}
"""
BARRIERS = {
    "rust": {
        "device": "device_memory_barrier",
        "threadgroup": "workgroup_memory_barrier",
        "both": "all_memory_barrier",
    },
    "opencl": {
        "device": "mem_fence(CLK_GLOBAL_MEM_FENCE)",
        "threadgroup": "mem_fence(CLK_LOCAL_MEM_FENCE)",
        "both": "mem_fence(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)",
    },
    "mojo": {kind: "threadfence()" for kind in ("device", "threadgroup", "both")},
}
FLAGS = {
    "device": "mem_flags::mem_device",
    "threadgroup": "mem_flags::mem_threadgroup",
    "both": "mem_flags::mem_device | mem_flags::mem_threadgroup",
}


def translate(tmp_path, body, target):
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL % body)
    options = {"threadgroup_memory_lengths": {"0": 64}}
    source = path.read_text()
    if "tile" not in body:
        path.write_text(source.replace("threadgroup int* tile [[threadgroup(0)]],", ""))
        options = {}
    return crosstl.translate(
        str(path), backend=target, format_output=False, source_options=options
    )


@pytest.mark.parametrize("target", BARRIERS)
@pytest.mark.parametrize("kind", FLAGS)
def test_a_fence_is_the_narrowest_barrier_of_its_memory(tmp_path, target, kind):
    body = f"atomic_thread_fence({FLAGS[kind]}, memory_order_seq_cst);"
    assert BARRIERS[target][kind] in translate(tmp_path, body, target)


@pytest.mark.parametrize("target", BARRIERS)
def test_a_relaxed_fence_is_nothing(tmp_path, target):
    body = "atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed);"
    code = translate(tmp_path, body, target)
    assert "fence" not in code and "barrier" not in code


@pytest.mark.parametrize("target", BARRIERS)
def test_a_sequentially_consistent_atomic_is_fenced(tmp_path, target):
    code = translate(tmp_path, "atomic_fetch_max(&total[i], 3);", target)
    assert code.count(BARRIERS[target]["both"]) == 2


def test_a_weak_exchange_loop_reaches_rust(tmp_path):
    body = """int seen = atomic_load_explicit(&total[i], memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(&total[i], &seen, seen * 2, memory_order_relaxed,
                                                  memory_order_relaxed)) {}"""
    code = translate(tmp_path, body, "rust")
    assert "atomic_compare_exchange" in code
    assert "&mut seen" in code
