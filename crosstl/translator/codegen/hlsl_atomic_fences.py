"""CrossGL ``atomicThreadFence`` in HLSL output.

CrossGL's ``atomicThreadFence(flags, order, scope)`` is MSL's ``atomic_thread_fence``: it orders the calling thread's accesses to the memory ``flags`` names, as seen
by the threads ``scope`` spans. The Metal importer writes one before and one after every sequentially consistent
atomic operation (``atomic_fetch_add`` without ``_explicit``), with every memory flag and device scope.

HLSL has three such fences, none of which waits for other threads: ``GroupMemoryBarrier`` for groupshared memory,
``DeviceMemoryBarrier`` for buffer and texture (UAV) memory and ``AllMemoryBarrier`` for both. Each "blocks
execution of all threads in a group until all [those] memory accesses have been completed" (HLSL intrinsic function
reference), so it completes every earlier access before any later one, which is at least what a fence of any
memory order asks: a relaxed fence orders nothing, and acquire, release, acquire-release and sequentially consistent
fences order a subset of what a completion barrier orders.

- ``mem_device`` and ``mem_texture`` name UAV memory. ``mem_threadgroup`` and ``mem_object_data`` (the object-to-mesh
  payload, which is groupshared in an HLSL amplification shader) name groupshared memory. ``mem_threadgroup_imageblock``
  names imageblock memory, which no HLSL program holds, and ``mem_none`` no memory, so neither adds a fence.
- The UAV fence spans the device and the groupshared fence the group, which contains every thread a groupshared
  access can reach, so thread, SIMD-group, threadgroup and device scopes take the fence of their memory. HLSL has no
  fence toward the host or other devices: system scope stays refused.
- A fence that names no memory an HLSL program holds orders nothing; it lowers to ``GroupMemoryBarrier``, the
  narrowest fence, which only costs time.
"""

from __future__ import annotations

__all__ = [
    "HLSL_FENCE_DEVICE_MEMORY_FLAGS",
    "HLSL_FENCE_GROUP_MEMORY_FLAGS",
    "HLSL_FENCE_THREAD_SCOPES",
    "hlsl_atomic_fence_intrinsic",
]

HLSL_FENCE_DEVICE_MEMORY_FLAGS = frozenset({"mem_device", "mem_texture"})
HLSL_FENCE_GROUP_MEMORY_FLAGS = frozenset({"mem_threadgroup", "mem_object_data"})
HLSL_FENCE_THREAD_SCOPES = frozenset(
    {
        "thread_scope_thread",
        "thread_scope_simdgroup",
        "thread_scope_threadgroup",
        "thread_scope_device",
    }
)


def hlsl_atomic_fence_intrinsic(flags, scope):
    """The HLSL fence for a fence on ``flags`` at ``scope``, or a refusal reason.

    ``flags`` is the set of known memory flag names and ``scope`` a known thread scope; every memory order lowers
    alike. Returns ``(intrinsic, None)`` or ``(None, reason)``.
    """
    if scope == "thread_scope_system":
        return None, "unsupported-system-thread-scope"
    if scope not in HLSL_FENCE_THREAD_SCOPES:
        return None, "unsupported-thread-scope"
    device = bool(flags & HLSL_FENCE_DEVICE_MEMORY_FLAGS)
    group = bool(flags & HLSL_FENCE_GROUP_MEMORY_FLAGS)
    if device and group:
        return "AllMemoryBarrier", None
    if device:
        return "DeviceMemoryBarrier", None
    return "GroupMemoryBarrier", None
