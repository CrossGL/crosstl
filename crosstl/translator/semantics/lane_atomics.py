"""Atomic operations on one lane of a vector in a buffer, for WGSL.

``atomicAdd(b.v.x, 1u)`` is valid in GLSL and HLSL, and in SPIR-V a pointer to the lane. WGSL has atomic scalars only:
the type of a vector's components is a concrete scalar (WGSL section 6.2.6), so no declaration of ``b.v`` allows it.
Buffers whose elements see such an operation are stored as 32-bit words, whose accesses are atomic where they need it.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .memory_places import root_name
from .scoped_walk import ScopedWalker

__all__ = ["element_name", "lane_atomic_elements"]

_TARGETS = frozenset({"wgsl", "webgpu"})
_ATOMICS = frozenset(
    {
        *("atomicAdd", "atomicSub", "atomicMin", "atomicMax", "atomicAnd", "atomicOr"),
        *("atomicXor", "atomicExchange", "atomicCompSwap", "atomicLoad", "atomicStore"),
    }
)


def element_name(type_node):
    """What tells the element type of the buffer or array of buffers ``type_node`` apart; a structure's is its name."""
    while True:
        if isinstance(type_node, A.ArrayType):
            type_node = type_node.element_type
        elif isinstance(type_node, A.PointerType):
            type_node = type_node.pointee_type
        elif isinstance(type_node, A.NamedType) and type_node.generic_args:
            type_node = type_node.generic_args[0]
        else:
            return getattr(type_node, "name", None) or str(type_node)


class _Lanes(ScopedWalker):
    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.elements = set()

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or not node.arguments:
            return
        name = call_name(node)
        if name not in _ATOMICS or name in self.scope.functions:
            return
        place = node.arguments[0]
        if isinstance(place, A.MemberAccessNode):
            vector = place.object_expr
        elif isinstance(place, A.ArrayAccessNode):
            vector = place.array_expr
        else:
            return
        held = self.scope.infer(vector)
        declared = self.scope.lookup(root_name(vector))
        if held is not None and held.lanes > 1 and declared is not None:
            self.elements.add(element_name(declared))


def lane_atomic_elements(program, target):
    """The :func:`element_name` of the buffers in which ``target`` cannot do an atomic operation of ``program``.

    A buffer parameter and its arguments have the same element type, so they are stored alike.
    """
    if str(target or "") not in _TARGETS or not isinstance(program, A.ShaderNode):
        return frozenset()
    lanes = _Lanes(program)
    lanes.run_program()
    return frozenset(lanes.elements)
