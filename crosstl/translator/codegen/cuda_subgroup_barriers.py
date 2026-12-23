"""CUDA and HIP output of the CrossGL subgroup barriers.

CrossGL takes its subgroup barriers from GL_KHR_shader_subgroup (:mod:`.spirv_subgroup_barriers`):
``subgroupBarrier`` waits for every active invocation of the subgroup and orders their buffer, image and shared
memory; ``subgroupExecutionBarrier`` waits without ordering memory, as Metal's ``simdgroup_barrier(mem_none)`` does;
``subgroupMemoryBarrier`` and its ``Buffer``, ``Shared`` and ``Image`` forms are subgroup-scope fences.

A CUDA subgroup is the warp. ``__syncwarp(mask)`` waits for the threads ``mask`` names and "guarantees memory
ordering among threads participating in the barrier" (CUDA C++ Programming Guide, "Synchronization Functions"), so
the control barriers are ``__syncwarp(__activemask())``: the active threads, as GL_KHR_shader_subgroup names them.
CUDA has no fence narrower than the thread block, so each subgroup fence is ``__threadfence_block()``, which orders
the same accesses for every thread of the block, the warp's threads among them.

HIP output keeps a 32-lane CUDA warp inside the wavefront (:mod:`.hip_cuda_warps`); its control barriers are that
module's ``__syncwarp`` helper, a release and an acquire fence at wavefront scope around
``__builtin_amdgcn_wave_barrier``, and its fences are ``__threadfence_block()`` as in CUDA.
"""

from __future__ import annotations

from .hip_cuda_warps import hip_cuda_warp_call

__all__ = ["SUBGROUP_BARRIER_FUNCTIONS", "subgroup_barrier_call"]

_CONTROL_BARRIERS = frozenset({"subgroupBarrier", "subgroupExecutionBarrier"})
_FENCES = frozenset(
    {
        "subgroupMemoryBarrier",
        "subgroupMemoryBarrierBuffer",
        "subgroupMemoryBarrierShared",
        "subgroupMemoryBarrierImage",
    }
)
SUBGROUP_BARRIER_FUNCTIONS = _CONTROL_BARRIERS | _FENCES


def subgroup_barrier_call(codegen, func_name, raw_args, refusal, backend):
    """The CUDA or HIP statement expression of the subgroup barrier ``func_name``, or ``None`` for any other call.

    ``backend`` is ``"CUDA"`` or ``"HIP"``; ``refusal`` is the backend's typed refusal.
    """
    if func_name not in SUBGROUP_BARRIER_FUNCTIONS:
        return None
    if raw_args:
        raise refusal(
            f"{backend} synchronization builtin '{func_name}' requires 0 arguments; "
            f"got {len(raw_args)}"
        )
    if func_name in _FENCES:
        return "__threadfence_block()"
    if backend == "HIP":
        return hip_cuda_warp_call(codegen, "__syncwarp", [], [])
    return "__syncwarp(__activemask())"
