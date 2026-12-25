"""Metal's ``atomicThreadFence`` for the targets whose memory barriers have no operands of their own.

``atomicThreadFence(flags, order, scope)`` is MSL's ``atomic_thread_fence`` (MSL 3.2 section 6.15.4). The Metal
importer also writes one before and after each sequentially consistent atomic function. Rust, Mojo and OpenCL C output
have CrossGL's ``memoryBarrier``, ``memoryBarrierBuffer``, ``memoryBarrierShared`` and ``memoryBarrierImage``, each an
acquire and release of its memory for the whole device, which covers every order and every scope up to the device. The
fence becomes the narrowest of them that covers its memory, and a relaxed fence or one over no memory becomes nothing.

A fence for ``thread_scope_system``, or over the payload of a mesh pipeline in a program that has one, has no such
barrier and stays, and the generator refuses it by name.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .integer_types import replace_call
from .rewrite import call, child_slot_list, get_child

__all__ = ["lower_atomic_fences"]

_FENCE = "atomicThreadFence"
_TARGETS = frozenset({"mojo", "opencl", "rust"})
_BARRIERS = {
    "mem_device": "memoryBarrierBuffer",
    "mem_threadgroup": "memoryBarrierShared",
    "mem_texture": "memoryBarrierImage",
}
# Memory that no program of these targets has.
_ABSENT = frozenset({"mem_none", "mem_threadgroup_imageblock"})
_PAYLOAD = "mem_object_data"
_ORDERS = frozenset(
    f"memory_order_{order}" for order in ("acquire", "release", "acq_rel", "seq_cst")
)
_RELAXED = "memory_order_relaxed"
_SCOPES = frozenset(
    f"thread_scope_{scope}"
    for scope in ("thread", "simdgroup", "threadgroup", "device")
)


def _flags(node):
    """The names that ``node`` joins with ``|``, or None where it is something else."""
    if isinstance(node, A.IdentifierNode):
        return {node.name}
    if isinstance(node, A.BinaryOpNode) and node.operator == "|":
        left, right = _flags(node.left), _flags(node.right)
        return None if left is None or right is None else left | right
    return None


def _barrier(fence, has_payload):
    """The barrier of a fence, "" where it orders nothing, or None where these targets have none."""
    arguments = list(fence.arguments or [])
    if len(arguments) != 3:
        return None
    flags = _flags(arguments[0])
    order, scope = (getattr(argument, "name", None) for argument in arguments[1:])
    if flags is None or not flags <= {*_BARRIERS, *_ABSENT, _PAYLOAD}:
        return None
    if scope not in _SCOPES or order not in {*_ORDERS, _RELAXED}:
        return None
    if _PAYLOAD in flags and has_payload:
        return None
    memory = flags & _BARRIERS.keys()
    if order == _RELAXED or not memory:
        return ""
    return _BARRIERS[next(iter(memory))] if len(memory) == 1 else "memoryBarrier"


def _is_fence(node):
    return isinstance(node, A.FunctionCallNode) and call_name(node) == _FENCE


def _has_payload(program):
    stages = getattr(program, "stages", None) or {}
    names = {str(getattr(stage, "value", stage)).lower() for stage in stages}
    return bool(names & {"mesh", "task", "object", "amplification"})


def lower_atomic_fences(program, target) -> int:
    """Rewrite the fences of ``program`` in place for ``target``; returns how many it rewrote."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    nodes = list(program.walk())
    if any(isinstance(node, A.FunctionNode) and node.name == _FENCE for node in nodes):
        return 0
    if not any(map(_is_fence, nodes)):
        return 0
    has_payload = _has_payload(program)
    count = 0
    for node in nodes:
        idle = []
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            statement = child
            if isinstance(child, A.ExpressionStatementNode):
                child = child.expression
            if not _is_fence(child):
                continue
            barrier = _barrier(child, has_payload)
            if barrier is None:
                continue
            if barrier:
                replace_call(child, call(barrier, []))
            elif isinstance(getattr(node, field), list):
                idle.append((field, statement))
            else:
                continue
            count += 1
        for field, statement in idle:
            kept = [item for item in getattr(node, field) if item is not statement]
            setattr(node, field, kept)
    return count
