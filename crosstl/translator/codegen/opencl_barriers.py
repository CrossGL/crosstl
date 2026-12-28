"""Order the storage classes of CrossGL barriers at their OpenCL C scopes."""

from __future__ import annotations

from .. import ast as A
from .opencl_refusals import refuse

_DEVICE = "CLK_GLOBAL_MEM_FENCE"
_ALL = "CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE"
_FENCES = {
    "allMemoryBarrier": _ALL,
    "AllMemoryBarrier": _ALL,
    "deviceMemoryBarrier": _DEVICE,
    "DeviceMemoryBarrier": _DEVICE,
}
_SYNC = {
    "AllMemoryBarrierWithGroupSync": _ALL,
    "DeviceMemoryBarrierWithGroupSync": _DEVICE,
}
DEVICE_BARRIERS = frozenset({*_FENCES, *_SYNC})


def device_barrier(name: str, read_write_images: bool) -> str:
    """A memory-only fence must never introduce a rendezvous between invocations."""
    flags = _FENCES.get(name) or _SYNC[name]
    fence = (
        f"atomic_work_item_fence({flags}, memory_order_acq_rel, memory_scope_device)"
    )
    if name in _FENCES:
        if read_write_images:
            refuse(
                f"function: {name} cannot order read-write images at device scope without a group barrier"
            )
        return fence
    if not read_write_images:
        return f"work_group_barrier({flags}, memory_scope_device)"

    # OpenCL C 6.15.8 and 6.15.15.6: an image fence orders peers only
    # through a workgroup barrier. Its scope must be the workgroup, so
    # keep separate device fences for the buffers on either side.
    group = (
        f"work_group_barrier({flags} | CLK_IMAGE_MEM_FENCE, memory_scope_work_group)"
    )
    return f"({fence}, {group}, {fence})"


def _builtin(gen, node):
    if isinstance(node, A.ExpressionStatementNode):
        node = node.expression
    if not (
        isinstance(node, A.FunctionCallNode)
        and isinstance(node.function, A.IdentifierNode)
        and not node.arguments
        and not node.generic_args
    ):
        return None
    name = node.function.name
    return None if name in gen.functions or name in gen.structs else name


def join_image_barriers(gen, statements):
    """Recognize only adjacent calls of the split group barriers used by the Rust importer."""
    index = 0
    while index < len(statements):
        first = _builtin(gen, statements[index])
        if first in _FENCES and index + 2 < len(statements):
            shared = _FENCES[first] == _ALL
            sync = (
                "AllMemoryBarrierWithGroupSync"
                if shared
                else "DeviceMemoryBarrierWithGroupSync"
            )
            execution = "workgroupBarrier" if shared else "workgroupExecutionBarrier"
            if (
                _builtin(gen, statements[index + 1]) == execution
                and _builtin(gen, statements[index + 2]) == first
                and sync not in gen.functions
                and sync not in gen.structs
            ):
                yield A.FunctionCallNode(A.IdentifierNode(sync), [])
                index += 3
                continue
        yield statements[index]
        index += 1
