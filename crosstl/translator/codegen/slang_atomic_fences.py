"""The Slang memory barrier that carries a CrossGL ``atomicThreadFence``.

CrossGL's ``atomicThreadFence(flags, order, scope)`` is Metal's ``atomic_thread_fence`` (MSL section 6.15.4); the
Metal importer also writes one before and after each atomic function that is sequentially consistent over all memory.
:mod:`.spirv_atomic_fences` describes the operands.

Slang has HLSL's three fences, each a memory barrier without a group synchronization, which slangc lowers to one
SPIR-V ``OpMemoryBarrier`` with ``AcquireRelease`` semantics:

* ``DeviceMemoryBarrier()`` orders buffer and image memory at ``Device`` scope;
* ``GroupMemoryBarrier()`` orders groupshared memory at ``Workgroup`` scope, which Vulkan allows in compute, mesh
  and task shaders only (VUID-StandaloneSpirv-None-07321);
* ``AllMemoryBarrier()`` orders all three at ``Device`` scope, valid in every stage.

An acquire-release barrier orders at least as strongly as an acquire, release or sequentially consistent fence (in
Vulkan a sequentially consistent barrier is an acquire-release one), and a relaxed fence orders nothing, so the fence
becomes the narrowest of the three whose memory and scope cover the fence's, or no statement:

* ``mem_device`` and ``mem_texture`` name the memory ``DeviceMemoryBarrier`` orders. ``mem_threadgroup`` is
  groupshared memory, which only compute, mesh and amplification stages have; in a helper function, whose calling
  stages the generator does not track, it is taken to be present, and ``AllMemoryBarrier`` (valid in any stage) orders
  it. ``mem_threadgroup_imageblock`` names no memory Slang has. ``mem_object_data`` is the mesh pipeline's task
  payload, which no Slang barrier is specified to order, so a fence on it in a mesh or amplification stage is refused.
* Every scope up to ``thread_scope_device`` is covered by the barrier's own scope; Slang has no barrier toward the host
  or other devices, so ``thread_scope_system`` is refused.
"""

from __future__ import annotations

from ..ast import BinaryOpNode
from ..refusals import SlangRefusal

__all__ = ["slang_atomic_fence_call"]

_FLAGS = frozenset(
    {
        "mem_none",
        "mem_device",
        "mem_threadgroup",
        "mem_texture",
        "mem_threadgroup_imageblock",
        "mem_object_data",
    }
)
_ORDERS = frozenset(
    {
        "memory_order_relaxed",
        "memory_order_acquire",
        "memory_order_release",
        "memory_order_acq_rel",
        "memory_order_seq_cst",
    }
)
_SCOPES = frozenset(
    {
        "thread_scope_thread",
        "thread_scope_simdgroup",
        "thread_scope_threadgroup",
        "thread_scope_device",
        "thread_scope_system",
    }
)
_WORKGROUP_STAGES = frozenset({"compute", "mesh", "amplification"})


def _operand_name(expr):
    name = getattr(expr, "name", expr)
    if not isinstance(name, str):
        return None
    return name.lstrip(":").rsplit("::", 1)[-1]


def _memory_flags(expr):
    if isinstance(expr, BinaryOpNode) and expr.op == "|":
        left, right = _memory_flags(expr.left), _memory_flags(expr.right)
        return None if left is None or right is None else left | right
    name = _operand_name(expr)
    return frozenset({name}) if name in _FLAGS else None


def _refuse(reason):
    return SlangRefusal(
        f"Slang cannot lower CrossGL atomicThreadFence without changing its semantics: {reason}"
    )


def slang_atomic_fence_call(codegen, args, statement_context):
    """The Slang barrier call (without ``;``) for ``atomicThreadFence(*args)``, or ``""`` for a fence that orders nothing."""
    if not statement_context:
        raise _refuse("atomicThreadFence is a statement and has no value")
    if len(args) != 3:
        raise _refuse(f"atomicThreadFence takes 3 arguments, got {len(args)}")
    flags = _memory_flags(args[0])
    order, scope = _operand_name(args[1]), _operand_name(args[2])
    if flags is None or order not in _ORDERS or scope not in _SCOPES:
        raise _refuse(
            "its memory flags, order and scope must be Metal mem_flags, memory_order and thread_scope names"
        )
    if scope == "thread_scope_system":
        raise _refuse(
            "Slang has no barrier toward the host or other devices (thread_scope_system)"
        )
    stage = (
        None
        if codegen.current_shader_type is None
        else codegen.slang_shader_stage_name(codegen.current_shader_type)
    )
    if "mem_object_data" in flags and stage in {"mesh", "amplification"}:
        raise _refuse("no Slang barrier orders the task payload (mem_object_data)")
    if order == "memory_order_relaxed":
        return ""
    device = bool(flags & {"mem_device", "mem_texture"})
    shared = "mem_threadgroup" in flags and (
        stage is None or stage in _WORKGROUP_STAGES
    )
    if device and shared:
        return "AllMemoryBarrier()"
    if device:
        return "DeviceMemoryBarrier()"
    if shared:
        return "GroupMemoryBarrier()" if stage is not None else "AllMemoryBarrier()"
    return ""
