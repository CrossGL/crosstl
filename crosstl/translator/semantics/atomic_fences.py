"""Metal's ``atomicThreadFence`` for the targets whose memory barriers have no operands of their own.

``atomicThreadFence(flags, order, scope)`` is MSL's ``atomic_thread_fence`` (MSL 3.2 section 6.15.4). The Metal
importer also writes one before and after each sequentially consistent atomic function. Rust, Mojo and OpenCL C output
have CrossGL's ``memoryBarrier``, ``memoryBarrierBuffer``, ``memoryBarrierShared`` and ``memoryBarrierImage``, each an
acquire and release of its memory for the whole device, which covers every order and every scope up to the device. The
fence becomes the narrowest of them that covers its memory, and a relaxed fence or one over no memory becomes nothing.

WGSL's barriers also make the workgroup wait, and ``textureBarrier`` needs a feature that not every implementation
has. So WGSL output gets one barrier for each memory of the fence that the program has: a sequentially consistent
atomic of a program with nothing but buffers stands between two ``storageBarrier()``. These barriers order memory
within the workgroup, as WGSL has none that reaches further.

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
_TARGETS = frozenset({"mojo", "opencl", "rust", "wgsl"})
_BARRIERS = {
    "mem_device": "memoryBarrierBuffer",
    "mem_threadgroup": "memoryBarrierShared",
    "mem_texture": "memoryBarrierImage",
}
_WORKGROUP = frozenset({"groupshared", "shared", "threadgroup", "workgroup"})
_IMAGE_TYPES = ("image", "texture", "rwbuffer")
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


def _type_name(node):
    return str(getattr(node, "name", None) or getattr(node, "__class__").__name__)


def _absent_memory(nodes):
    """The memory flags for which a program of ``nodes`` declares nothing."""
    absent = {"mem_threadgroup", "mem_texture"}
    for node in nodes:
        qualifiers = {
            str(getattr(qualifier, "name", qualifier)).lower()
            for qualifier in getattr(node, "qualifiers", None) or ()
        }
        space = str(getattr(node, "address_space", None) or "").lower()
        if _WORKGROUP & {*qualifiers, space}:
            absent.discard("mem_threadgroup")
        if isinstance(node, A.TypeNode) and any(
            word in _type_name(node).lower() for word in _IMAGE_TYPES
        ):
            absent.discard("mem_texture")
    return frozenset(absent)


def _barriers(fence, has_payload, absent=frozenset(), separate=False):
    """The barriers of a fence, () where it orders nothing, or None where these targets have none.

    A ``separate`` barrier stands for each memory, otherwise one for all of them.
    """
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
    memory = [name for name in _BARRIERS if name in flags - absent]
    if order == _RELAXED:
        return ()
    if separate or len(memory) < 2:
        return tuple(_BARRIERS[name] for name in memory)
    return ("memoryBarrier",)


def _is_fence(node):
    return isinstance(node, A.FunctionCallNode) and call_name(node) == _FENCE


def _has_payload(program):
    stages = getattr(program, "stages", None) or {}
    names = {str(getattr(stage, "value", stage)).lower() for stage in stages}
    return bool(names & {"mesh", "task", "object", "amplification"})


def _with_barriers(statements, barriers_of):
    """``statements`` with the barriers of each fence in its place, and the number of fences."""
    result, count = [], 0
    for statement in statements:
        fence = getattr(statement, "expression", statement)
        barriers = barriers_of(fence) if _is_fence(fence) else None
        if barriers is None:
            result.append(statement)
            continue
        count += 1
        result += [A.ExpressionStatementNode(call(name, [])) for name in barriers]
    return result, count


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
    separate = str(target).lower() == "wgsl"
    absent = _absent_memory(nodes) if separate else frozenset()

    def barriers_of(fence):
        return _barriers(fence, has_payload, absent, separate)

    count = 0
    for node in nodes:
        lists = set()
        for field, key in child_slot_list(node):
            if isinstance(getattr(node, field), list):
                lists.add(field)
                continue
            child = get_child(node, field, key)
            fence = getattr(child, "expression", child)
            barriers = barriers_of(fence) if _is_fence(fence) else None
            if barriers is None or len(barriers) != 1:
                continue
            replace_call(fence, call(barriers[0], []))
            count += 1
        for field in lists:
            statements, changed = _with_barriers(getattr(node, field), barriers_of)
            if changed:
                setattr(node, field, statements)
                count += changed
    return count
