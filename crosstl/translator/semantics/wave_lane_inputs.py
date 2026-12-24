"""Wave operations that read the lane number or the lane count, written with the built-in inputs they read.

WGSL has ``subgroup_invocation_id`` and ``subgroup_size`` only as entry-point parameters. The WGSL generator binds
them for an entry point that calls ``WaveGetLaneIndex()``, but a helper function sees them only as arguments, so a
helper's operations are rewritten here to read ``gl_SubgroupInvocationID`` and ``gl_SubgroupSize`` by name, which
:mod:`.builtin_input_reads` then passes on:

* ``WaveGetLaneIndex()`` and ``WaveGetLaneCount()`` are the built-ins themselves;
* ``WaveIsFirstLane()`` compares the lane number with the first active lane's;
* ``QuadReadLaneAt(value, lane)`` with a computed lane reads lane ``(id & ~3) | (lane & 3)`` of the subgroup.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import child_slots, get_child, set_child

__all__ = ["name_wave_lane_inputs"]

_LANE = "gl_SubgroupInvocationID"
_VALUES = {"WaveGetLaneIndex": _LANE, "WaveGetLaneCount": "gl_SubgroupSize"}


def _lane():
    return A.IdentifierNode(_LANE)


def _unsigned(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _written_with_inputs(node):
    arguments = list(node.arguments or [])
    if node.operation in _VALUES and not arguments:
        return A.IdentifierNode(_VALUES[node.operation])
    if node.operation == "WaveIsFirstLane" and not arguments:
        return A.BinaryOpNode(
            A.WaveOpNode("WaveReadLaneFirst", [_lane()]), "==", _lane()
        )
    if (
        node.operation == "QuadReadLaneAt"
        and len(arguments) == 2
        and not isinstance(arguments[1], A.LiteralNode)
    ):
        quad = A.BinaryOpNode(_lane(), "&", _unsigned(0xFFFFFFFC))
        lane = A.FunctionCallNode(A.IdentifierNode("uint"), [arguments[1]])
        lane = A.BinaryOpNode(lane, "&", _unsigned(3))
        return A.WaveOpNode(
            "WaveReadLaneAt", [arguments[0], A.BinaryOpNode(quad, "|", lane)]
        )
    return None


def name_wave_lane_inputs(function) -> int:
    """Rewrite the operations of ``function`` that read a lane built-in, in place; returns how many."""
    count = 0

    def visit(node):
        nonlocal count
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            visit(child)
            if isinstance(child, A.WaveOpNode):
                written = _written_with_inputs(child)
                if written is not None:
                    set_child(node, field, key, written)
                    count += 1

    if getattr(function, "body", None) is not None:
        visit(function.body)
    return count
