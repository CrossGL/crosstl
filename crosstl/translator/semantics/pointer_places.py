"""The places of a program that hold pointers, and arrays that are written there.

An array where C wants a pointer is the address of its first element (C99 6.3.2.1): ``total(p.values, 3)`` passes
``&p.values[0]``. The generators follow the name of an array into a function, and not every one a member or a row, so
:func:`point_into_arrays` writes those as the address of the element.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import is_generic_pointer_type, is_null_pointer
from .brace_initializers import parameter_types_by_call
from .hub_types import call_name
from .rewrite import get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["PointerPlaces", "is_pointer_type", "point_into_arrays"]


def point_into_arrays(program) -> None:
    """Write each member or row of an array that stands where a pointer is wanted as the address of its element 0."""
    if isinstance(program, A.ShaderNode):
        PointerPlaces(program).run_program()


class PointerPlaces(ScopedWalker):
    """Visits the values that initialize, are assigned to, are returned as and are passed as pointers."""

    # The nodes that become an address where they are arrays.
    places = (A.MemberAccessNode, A.ArrayAccessNode)

    def __init__(self, program):
        super().__init__(program)
        self.parameters = parameter_types_by_call(program)
        self.returned = None

    def run(self, function, stage):
        self.returned = function.return_type
        super().run(function, stage)

    def pointer(self, value):
        """The pointer type of ``value``, or ``None``."""
        if value is None or is_null_pointer(value):
            return None
        if isinstance(value, A.TernaryOpNode):
            return self.pointer(value.true_expr) or self.pointer(value.false_expr)
        if isinstance(value, A.BinaryOpNode) and value.operator in ("+", "-"):
            return self.pointer(value.left)
        found = self.scope.node_type(value)
        return found if is_pointer_type(found) else None

    def filled(self, value, wanted):
        """``value`` as it is written where a pointer of the type ``wanted`` is, which may be no pointer."""
        if value is None or not is_pointer_type(wanted):
            return value
        if isinstance(value, A.TernaryOpNode):
            value.true_expr = self.filled(value.true_expr, wanted)
            value.false_expr = self.filled(value.false_expr, wanted)
        elif isinstance(value, A.BinaryOpNode) and value.operator in ("+", "-"):
            value.left = self.filled(value.left, wanted)
            if value.operator == "+":
                value.right = self.filled(value.right, wanted)
        elif isinstance(value, self.places) and self.is_array(value):
            zero = A.LiteralNode(0, A.PrimitiveType("int"))
            return A.UnaryOpNode("&", A.ArrayAccessNode(value, zero))
        return value

    def is_array(self, value):
        """Whether ``value`` is an array with a size: one without is a buffer, which every target has a pointer to."""
        found = self.scope.node_type(value)
        return isinstance(found, A.ArrayType) and found.size is not None

    def fill(self, node, field, wanted, key=None):
        value = get_child(node, field, key)
        filled = self.filled(value, wanted)
        if filled is not value:
            set_child(node, field, key, filled)

    def visit_declaration(self, node):
        if node.initial_value is not None:
            self.fill(node, "initial_value", node.var_type)

    def visit(self, node):
        if isinstance(node, A.AssignmentNode):
            self.fill(node, "value", self.pointer(node.target))
        elif isinstance(node, A.ReturnNode):
            self.fill(node, "value", self.returned)
        elif isinstance(node, A.FunctionCallNode):
            key = (call_name(node), len(node.arguments or []))
            for index, wanted in enumerate(self.parameters.get(key) or ()):
                self.fill(node, "arguments", wanted, index)


def is_pointer_type(found) -> bool:
    """Whether the type ``found`` is a pointer."""
    return isinstance(found, A.PointerType) or is_generic_pointer_type(found)
