"""``(&v.x)[i]``: CUDA's and HIP's way to select a component of a vector with an index.

Their vectors have no subscript, so C++ programs count on from the address of the first component. No other target has
the address of a component, and CrossGL has the subscript: :func:`write_component_subscripts` writes ``v[i]``, and
``v[i + 1]`` for ``(&v.y)[i]``.
"""

from __future__ import annotations

from .. import ast as A
from .memory_places import literal_int
from .rewrite import child_slots, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["write_component_subscripts"]

_KEEPS = frozenset({"", "cgl", "crossgl", "cuda", "hip"})
_LANES = {"x": 0, "y": 1, "z": 2, "w": 3}


class _Addresses(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.found = {}

    def visit(self, node):
        if isinstance(node, A.ArrayAccessNode):
            base, index = node.array_expr, node.index_expr
        elif isinstance(node, A.UnaryOpNode) and node.operator == "*":
            base, index = node.operand, A.LiteralNode(0, A.PrimitiveType("int"))
            if isinstance(base, A.BinaryOpNode) and base.operator == "+":
                base, index = base.left, base.right
        else:
            return
        if not (isinstance(base, A.UnaryOpNode) and base.operator == "&"):
            return
        place = base.operand
        if not isinstance(place, A.MemberAccessNode) or place.member not in _LANES:
            return
        vector = self.scope.infer(place.object_expr)
        if vector is None or vector.lanes <= _LANES[place.member] or vector.lanes < 2:
            return
        self.found[id(node)] = A.ArrayAccessNode(
            place.object_expr, _moved(index, _LANES[place.member])
        )


def _moved(index, lane):
    if not lane:
        return index
    known, integer = literal_int(index), A.PrimitiveType("int")
    if known is not None:
        return A.LiteralNode(known + lane, integer)
    return A.BinaryOpNode(index, "+", A.LiteralNode(lane, integer))


def write_component_subscripts(program, target) -> None:
    """Write each element behind the address of a vector's component as a component of the vector."""
    if str(target or "").lower() in _KEEPS or not isinstance(program, A.ShaderNode):
        return
    if not any(
        isinstance(node, A.UnaryOpNode)
        and node.operator == "&"
        and isinstance(node.operand, A.MemberAccessNode)
        for node in program.walk()
    ):
        return
    walker = _Addresses(program)
    walker.run_program()

    def replace(node):
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            while id(child) in walker.found:
                child = walker.found.pop(id(child))
                set_child(node, field, key, child)
            replace(child)

    if walker.found:
        replace(program)
