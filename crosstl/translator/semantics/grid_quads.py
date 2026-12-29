"""Quad reads of thread groups that declare their quads, for the targets whose quads are four lanes of a subgroup.

With ``layout(derivative_group_quadsKHR) in;`` the quads are 2x2 blocks of the thread group (:mod:`.derivative_groups`),
which the HLSL importer writes for a thread group with even x and y. WGSL's ``quadBroadcast`` and ``quadSwapX`` read
four consecutive lanes of a subgroup instead, and so do rust-gpu's instructions, which cannot declare a group at all.
In an 8x8 thread group, the row below is eight lanes away, which may be in another subgroup.

:func:`exchange_grid_quads` writes such a read as an exchange through workgroup memory, which :mod:`.warp` lowers for
CUDA's shuffles: every invocation stores its value, waits, and reads the slot of its neighbour. The barrier needs
control flow that every invocation follows, so a read under a varying condition is refused there.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.call_graph import CallGraph
from .derivative_groups import LINEAR, QUADS, declared_derivative_group
from .hub_types import call_name
from .implicit_lod import (
    COMPUTE_WITH_QUADS,
    _BaseLevelRewriter,
    _StageReach,
    rewrite_stage_functions,
)
from .rewrite import call, child_slot_list, clone, get_child, set_child
from .warp import GROUP_SHUFFLE

__all__ = ["exchange_grid_quads"]

# The declared quads that the subgroup operations of a target do not read.
_EXCHANGED = {"wgsl": {QUADS}, "webgpu": {QUADS}, "rust": {QUADS, LINEAR}}
_LANE = "gl_LocalInvocationIndex"
# The lane of the quad that a read takes from, as the bits in which it differs from the invocation's own.
_ACROSS = {"QuadReadAcrossX": 1, "QuadReadAcrossY": 2, "QuadReadAcrossDiagonal": 3}
_READS = frozenset({*_ACROSS, "QuadReadLaneAt"})


def _operation(node):
    if isinstance(node, A.WaveOpNode):
        return node.operation
    return call_name(node) if isinstance(node, A.FunctionCallNode) else None


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _binary(left, operator, right):
    return A.BinaryOpNode(left, operator, right)


def _lane_index():
    return A.IdentifierNode(_LANE)


def _row_bit():
    """1 in the second row of a 2x2 quad."""
    width = A.MemberAccessNode(A.IdentifierNode("gl_WorkGroupSize"), "x")
    return _binary(_binary(_lane_index(), "/", width), "&", _uint(1))


class _Exchanges(_BaseLevelRewriter):
    """Replaces the quad reads of the functions that stages with declared quads reach."""

    def __init__(self, graph, target, group, clone_names):
        super().__init__(graph, target, True, clone_names)
        self.group = group
        self.count = 0

    def _walk(self, node):
        if node is None:
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            self._walk(child)
            if _operation(child) in _READS:
                set_child(node, field, key, self._exchange(child))
        if isinstance(node, A.FunctionCallNode) and call_name(node) in self.clone_names:
            node.function = A.IdentifierNode(self.clone_names[call_name(node)])
            node.name = node.function

    def _exchange(self, node):
        operation = _operation(node)
        self.count += 1
        if operation in _ACROSS:
            source = self._across(_ACROSS[operation])
        else:
            source = self._lane(call("uint", [clone(node.arguments[1])]))
        return call(GROUP_SHUFFLE, [node.arguments[0], source])

    def _across(self, bits):
        """The local index of the invocation whose place in the quad differs in ``bits``."""
        if self.group == LINEAR:
            return _binary(_lane_index(), "^", _uint(bits))
        source = (
            _binary(_lane_index(), "^", _uint(bits & 1)) if bits & 1 else _lane_index()
        )
        if bits & 2:
            width = A.MemberAccessNode(A.IdentifierNode("gl_WorkGroupSize"), "x")
            down = _binary(source, "+", width)
            up = _binary(clone(source), "-", clone(width))
            return A.TernaryOpNode(_binary(_row_bit(), "==", _uint(0)), down, up)
        return source

    def _lane(self, lane):
        """The local index of the invocation in place ``lane`` of the quad."""
        if self.group == LINEAR:
            first = _binary(_lane_index(), "&", A.UnaryOpNode("~", _uint(3)))
            return _binary(first, "+", _binary(lane, "&", _uint(3)))
        width = A.MemberAccessNode(A.IdentifierNode("gl_WorkGroupSize"), "x")
        first = _binary(
            _binary(_lane_index(), "-", _binary(_lane_index(), "&", _uint(1))),
            "-",
            _binary(_row_bit(), "*", width),
        )
        column = _binary(lane, "&", _uint(1))
        row = _binary(_binary(clone(lane), ">>", _uint(1)), "&", _uint(1))
        return _binary(
            _binary(first, "+", column), "+", _binary(row, "*", clone(width))
        )


def _quad_closure(graph):
    """Which functions read across their quad, directly or through calls."""
    reads = [
        function.body is not None
        and any(_operation(node) in _READS for node in function.body.walk())
        for function in graph.functions
    ]
    changed = True
    while changed:
        changed = False
        for index, edges in enumerate(graph.edges):
            if not reads[index] and any(reads[callee] for callee in edges):
                reads[index] = changed = True
    return reads


def exchange_grid_quads(program, target) -> bool:
    """Write the quad reads of compute stages with declared quads as exchanges; returns whether there were any."""
    exchanged = _EXCHANGED.get(str(target or "").lower())
    stages = getattr(program, "stages", None) or {}
    if not exchanged:
        return False
    groups = {declared_derivative_group(stage) for stage in stages.values()} & exchanged
    if not groups:
        return False
    graph = CallGraph(program)
    reads = _quad_closure(graph)
    if not any(reads):
        return False
    rewriters = []

    def rewriter_for(clone_names):
        rewriters.append(_Exchanges(graph, target, sorted(groups)[-1], clone_names))
        return rewriters[0]

    rewrite_stage_functions(
        program,
        graph,
        _StageReach(program, graph, quads=True),
        reads,
        frozenset({COMPUTE_WITH_QUADS}),
        rewriter_for,
    )
    return rewriters[0].count > 0
