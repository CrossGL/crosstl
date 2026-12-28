"""``(&v.x)[i]``: CUDA's and HIP's way to select a component of a vector with an index.

Their vectors have no subscript, so C++ programs count on from the address of the first component. No other target has
the address of a component, and CrossGL has the subscript: :func:`write_component_subscripts` writes ``v[i]``, and
``v[i + 1]`` for ``(&v.y)[i]``.

OpenCL C and Mojo have pointers, and there a component's address that is kept is written as one into the vector,
``(float*)(&v) + 1`` for ``&v.y``.
"""

from __future__ import annotations

from .. import ast as A
from .memory_places import literal_int
from .rewrite import child_slots, clone, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["write_component_subscripts"]

_KEEPS = frozenset({"", "cgl", "crossgl", "cuda", "hip"})
_WITH_POINTERS = frozenset({"opencl", "mojo"})
_LANES = {"x": 0, "y": 1, "z": 2, "w": 3}


class _Addresses(ScopedWalker):
    def __init__(self, program, keeps_pointers):
        super().__init__(program)
        self.keeps_pointers = keeps_pointers
        self.found = {}

    def visit(self, node):
        if (
            self.keeps_pointers
            and isinstance(node, A.UnaryOpNode)
            and node.operator == "&"
        ):
            self.address(node)
            return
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
        lane = self.lane(base.operand)
        if lane is not None:
            self.found[id(node)] = A.ArrayAccessNode(
                base.operand.object_expr, _moved(index, lane)
            )

    def lane(self, place):
        """The number of the vector's component that ``place`` names, or ``None``."""
        if not isinstance(place, A.MemberAccessNode) or place.member not in _LANES:
            return None
        lane, vector = _LANES[place.member], self.scope.infer(place.object_expr)
        if vector is None or vector.lanes <= lane or vector.lanes < 2:
            return None
        return lane

    def address(self, node):
        """Take the address of the component ``&v.y`` from that of the vector."""
        lane = self.lane(node.operand)
        if lane is None:
            return
        vector = node.operand.object_expr
        kind = self.scope.node_type(vector)
        element = getattr(kind, "element_type", None)
        if not isinstance(kind, A.VectorType) or element is None:
            return
        first = A.PointerReinterpretNode(
            A.UnaryOpNode("&", vector), A.PointerType(clone(element))
        )
        self.found[id(node)] = _moved_pointer(first, lane)


def _moved_pointer(pointer, lane):
    if not lane:
        return pointer
    return A.BinaryOpNode(pointer, "+", A.LiteralNode(lane, A.PrimitiveType("int")))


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
    walker = _Addresses(program, str(target).lower() in _WITH_POINTERS)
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
