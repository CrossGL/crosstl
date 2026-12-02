"""HLSL output carries CrossGL ``atomicThreadFence`` with the HLSL memory fence that covers it.

HLSL output lowered only ``atomicThreadFence(mem_threadgroup, memory_order_acq_rel, thread_scope_threadgroup)`` and
refused every other fence, so each Metal atomic function without ``_explicit`` (sequentially consistent, which the
Metal importer writes between two device-scope fences on every memory flag) was refused. See
:mod:`crosstl.translator.codegen.hlsl_atomic_fences`.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.directx_values import DirectXAtomicFenceLoweringError
from crosstl.translator.codegen.hlsl_atomic_fences import hlsl_atomic_fence_intrinsic

METAL_ATOMICS = """#include <metal_stdlib>
using namespace metal;

kernel void probe(device int* values [[buffer(0)]],
                  device atomic_int* counters [[buffer(1)]],
                  device atomic_uint* flags [[buffer(2)]],
                  uint3 id [[thread_position_in_grid]]) {
    uint i = id.x;
    int operand = values[i];
    atomic_fetch_add(&counters[i], operand);
    int previous = atomic_exchange(&counters[i], operand + 1);
    int expected = operand;
    bool swapped = atomic_compare_exchange_weak(&counters[i], &expected, previous);
    atomic_fetch_or(&flags[i], 4u);
    values[i] = previous + expected + int(swapped);
}
"""


def _fence_shader(flags, order, scope):
    return f"""
shader Fence {{
    compute {{
        layout(local_size_x = 64) in;
        void main() {{
            atomicThreadFence({flags}, {order}, {scope});
        }}
    }}
}}
"""


def _translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


@pytest.mark.parametrize(
    ("flags", "scope", "intrinsic"),
    [
        ({"mem_threadgroup"}, "thread_scope_threadgroup", "GroupMemoryBarrier"),
        ({"mem_object_data"}, "thread_scope_threadgroup", "GroupMemoryBarrier"),
        ({"mem_device"}, "thread_scope_device", "DeviceMemoryBarrier"),
        ({"mem_texture"}, "thread_scope_simdgroup", "DeviceMemoryBarrier"),
        ({"mem_device", "mem_threadgroup"}, "thread_scope_device", "AllMemoryBarrier"),
        ({"mem_none"}, "thread_scope_thread", "GroupMemoryBarrier"),
        ({"mem_threadgroup_imageblock"}, "thread_scope_device", "GroupMemoryBarrier"),
    ],
)
def test_fence_intrinsic_covers_the_named_memory(flags, scope, intrinsic):
    assert hlsl_atomic_fence_intrinsic(frozenset(flags), scope) == (intrinsic, None)


def test_system_scope_has_no_hlsl_fence():
    assert hlsl_atomic_fence_intrinsic(
        frozenset({"mem_device"}), "thread_scope_system"
    ) == (None, "unsupported-system-thread-scope")


@pytest.mark.parametrize(
    ("flags", "order", "scope", "intrinsic"),
    [
        (
            "mem_device",
            "memory_order_seq_cst",
            "thread_scope_device",
            "DeviceMemoryBarrier",
        ),
        (
            "mem_threadgroup",
            "memory_order_relaxed",
            "thread_scope_threadgroup",
            "GroupMemoryBarrier",
        ),
        (
            "mem_device | mem_threadgroup",
            "memory_order_acquire",
            "thread_scope_device",
            "AllMemoryBarrier",
        ),
    ],
)
def test_crossgl_fences_lower_to_hlsl_fences(tmp_path, flags, order, scope, intrinsic):
    code = _translate(tmp_path, "fence.cgl", _fence_shader(flags, order, scope))
    assert f"{intrinsic}();" in code
    assert "atomicThreadFence" not in code


def test_system_scope_fence_stays_refused(tmp_path):
    source = _fence_shader("mem_device", "memory_order_seq_cst", "thread_scope_system")
    with pytest.raises(DirectXAtomicFenceLoweringError) as refusal:
        _translate(tmp_path, "system.cgl", source)
    assert refusal.value.reason == "unsupported-system-thread-scope"


def test_metal_sequentially_consistent_atomics_translate(tmp_path):
    code = _translate(tmp_path, "atomics.metal", METAL_ATOMICS)
    # Each of the four atomic calls sits between two fences on every Metal memory flag; the importer writes one
    # fence between two consecutive atomic calls.
    assert code.count("AllMemoryBarrier();") == 6
    assert "InterlockedAdd" in code
    assert "InterlockedExchange" in code
    assert "InterlockedCompareExchange" in code
    assert "InterlockedOr" in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize("spirv", [False, True], ids=["dxil", "spirv"])
def test_dxc_compiles_the_fenced_atomics(tmp_path, spirv):
    shader = tmp_path / "atomics.hlsl"
    shader.write_text(
        _translate(tmp_path, "atomics.metal", METAL_ATOMICS), encoding="utf-8"
    )
    command = [shutil.which("dxc"), "-T", "cs_6_0", "-E", "CSMain", str(shader)]
    command += ["-spirv"] if spirv else []
    command += ["-Fo", str(tmp_path / "atomics.bin")]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
