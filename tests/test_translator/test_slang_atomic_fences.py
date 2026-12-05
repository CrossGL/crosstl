"""Slang output lowers a CrossGL ``atomicThreadFence`` to one of Slang's three memory barriers.

The Metal importer writes a sequentially consistent fence over all memory around each Metal atomic function, and the
Slang generator refused every fence. ``slang_atomic_fences`` picks the narrowest of ``DeviceMemoryBarrier``,
``GroupMemoryBarrier`` and ``AllMemoryBarrier`` that covers the fence's memory in its stage, and writes nothing for a
fence that orders nothing.
"""

import re
import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.refusals import SlangRefusal

COMPUTE = """
shader Fence {
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        buffer int* outp;
        shared int tile[4];
        void main() {
            uint i = gl_LocalInvocationID.x;
            tile[i] = int(i);
            atomicThreadFence(%s);
            outp[i] = tile[i];
        }
    }
}
"""

FRAGMENT = """
shader Fence {
    fragment {
        vec4 main() @ gl_FragColor {
            atomicThreadFence(%s);
            return vec4(1.0);
        }
    }
}
"""

BARRIERS = ("AllMemoryBarrier", "DeviceMemoryBarrier", "GroupMemoryBarrier")


def translate(tmp_path, source, name="probe.cgl"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(source))
    output = crosstl.translate(str(path), backend="slang", format_output=False)
    if shutil.which("slangc"):
        entry = re.search(
            r'\[shader\("\w+"\)\]\s*(?:\[[^\]]*\]\s*)*\w+\s+(\w+)\(', output
        )
        assert entry is not None, output
        entry = entry.group(1)
        (tmp_path / "out.slang").write_text(output)
        checked = subprocess.run(
            [
                "slangc",
                "out.slang",
                "-target",
                "spirv",
                "-entry",
                entry,
                "-o",
                "out.spv",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
    return output


def barrier_calls(output):
    return [
        line.strip()
        for line in output.splitlines()
        if any(name in line for name in BARRIERS)
    ]


@pytest.mark.parametrize(
    "operands, barrier",
    [
        (
            "mem_device | mem_threadgroup | mem_threadgroup_imageblock | mem_texture | mem_object_data, "
            "memory_order_seq_cst, thread_scope_device",
            "AllMemoryBarrier();",
        ),
        (
            "mem_threadgroup | mem_texture, memory_order_acq_rel, thread_scope_threadgroup",
            "AllMemoryBarrier();",
        ),
        (
            "mem_device, memory_order_acquire, thread_scope_simdgroup",
            "DeviceMemoryBarrier();",
        ),
        (
            "mem_texture, memory_order_release, thread_scope_device",
            "DeviceMemoryBarrier();",
        ),
        (
            "mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup",
            "GroupMemoryBarrier();",
        ),
    ],
)
def test_compute_fence_is_the_narrowest_covering_barrier(tmp_path, operands, barrier):
    output = translate(tmp_path, COMPUTE % operands)
    assert barrier_calls(output) == [barrier]
    assert "WithGroupSync" not in output


@pytest.mark.parametrize(
    "operands",
    [
        "mem_device, memory_order_relaxed, thread_scope_device",
        "mem_none, memory_order_seq_cst, thread_scope_device",
    ],
)
def test_fence_that_orders_nothing_writes_no_barrier(tmp_path, operands):
    output = translate(tmp_path, COMPUTE % operands)
    assert barrier_calls(output) == []
    assert "atomicThreadFence" not in output


def test_fragment_fence_orders_device_memory_only(tmp_path):
    # A fragment stage has no groupshared memory, and GroupMemoryBarrier's Workgroup scope is not valid there.
    output = translate(
        tmp_path,
        FRAGMENT
        % "mem_threadgroup | mem_device, memory_order_seq_cst, thread_scope_threadgroup",
    )
    assert barrier_calls(output) == ["DeviceMemoryBarrier();"]


def test_system_scope_fence_is_refused(tmp_path):
    with pytest.raises(SlangRefusal, match="thread_scope_system"):
        translate(
            tmp_path,
            COMPUTE % "mem_device, memory_order_seq_cst, thread_scope_system",
        )


def test_metal_atomic_function_reaches_slang(tmp_path):
    output = translate(
        tmp_path,
        """
        #include <metal_stdlib>
        using namespace metal;
        kernel void probe(device atomic_int* counter [[buffer(0)]], device int* outp [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) {
            outp[gid] = atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        """,
        name="probe.metal",
    )
    assert "InterlockedAdd" in output
    assert barrier_calls(output) == ["DeviceMemoryBarrier();"]
