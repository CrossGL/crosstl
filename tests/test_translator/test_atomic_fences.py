"""Metal's fences and weak exchanges in Rust, Mojo, OpenCL C and WGSL output."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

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


def wgsl_barriers(tmp_path, body):
    code = translate(tmp_path, body, "wgsl")
    if validators.available("wgsl"):
        verdict = validators.validate("wgsl", code, "compute")
        assert verdict.accepted, verdict.log
    return re.findall(r"(\w+Barrier)\(\);", code)


@pytest.mark.parametrize(
    "flags, expected",
    [
        ("mem_flags::mem_device", ["storageBarrier"]),
        ("mem_flags::mem_threadgroup", ["workgroupBarrier"]),
        (
            "mem_flags::mem_device | mem_flags::mem_threadgroup",
            ["storageBarrier", "workgroupBarrier"],
        ),
        ("mem_flags::mem_device | mem_flags::mem_texture", ["storageBarrier"]),
        ("mem_flags::mem_none", []),
    ],
)
def test_wgsl_has_a_barrier_for_each_memory_of_the_program(tmp_path, flags, expected):
    body = f"tile[i % 16] = 1; atomic_thread_fence({flags}, memory_order_seq_cst);"
    assert wgsl_barriers(tmp_path, body) == expected


def test_a_relaxed_fence_is_nothing_in_wgsl(tmp_path):
    body = "atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed);"
    assert wgsl_barriers(tmp_path, body) == []


def test_every_invocation_reaches_a_fence_of_a_branch_in_wgsl(tmp_path):
    body = "if (i > 2) { atomic_fetch_max(&total[i], 3); }"
    assert wgsl_barriers(tmp_path, body) == ["storageBarrier"] * 2


def test_sequentially_consistent_atomics_count_in_wgsl(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void count(device atomic_int* total [[buffer(0)]], device int* seen [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    int before = atomic_fetch_add(&total[0], 5);
    if (before == 7) { atomic_store(&total[1], before + 1); }
    int last = atomic_load(&total[0]);
    seen[i] = last;
    atomic_exchange(&total[2], 9);
}
"""
    values = kernel_values(tmp_path, source, "wgsl", [("i", [7, 0, 0]), ("i", [0])], 1)
    assert values == [[12, 8, 9], [12]]


def test_wgsl_orders_the_images_of_a_program(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
kernel void probe(device atomic_int* total [[buffer(0)]],
                  texture2d<uint, access::write> image [[texture(0)]], uint2 i [[thread_position_in_grid]]) {
    image.write(uint4(1), i);
    atomic_fetch_add(&total[0], 1);
}
""")
    code = crosstl.translate(str(path), "wgsl", format_output=False)
    assert code.count("storageBarrier();") == code.count("textureBarrier();") == 2
    assert "workgroupBarrier" not in code


def test_wgsl_refuses_a_fence_that_reaches_beyond_the_device(tmp_path):
    body = (
        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, "
        "thread_scope_system);"
    )
    with pytest.raises(ValueError, match="atomicThreadFence"):
        translate(tmp_path, body, "wgsl")
