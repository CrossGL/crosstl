"""Null pointers, and arrays used as pointers, in Mojo output.

A Mojo pointer always points at something: ``UnsafePointer`` has no null value and no conversion to ``Bool``. An
``nullptr`` becomes ``unsafe_dangling()`` of the pointer type that its place has, an address no object has, and a pointer
where a condition is expected is compared with it. :func:`type_pointer_values` gives each ``nullptr`` that type, as the
annotation :data:`NULL_POINTER`, before the generator writes the program.

A Mojo array has no conversion to a pointer either, so an array where a pointer is wanted becomes ``&a[0]``.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.atomic_forms import shared_variable_names
from ..semantics.brace_initializers import parameter_types_by_call
from ..semantics.hub_types import call_name
from ..semantics.rewrite import get_child, set_child
from ..semantics.scoped_walk import ScopedWalker
from .generic_pointer_spaces import is_generic_pointer_type, is_null_pointer

__all__ = ["NULL_POINTER", "type_pointer_values"]

_PLACES = (A.IdentifierNode, A.MemberAccessNode, A.ArrayAccessNode)
NULL_POINTER = "mojo_null_pointer"


def type_pointer_values(program) -> None:
    """Annotate each ``nullptr`` of ``program`` with its type, and compare the pointers that conditions test."""
    _NullPointers(program).run_program()


def _null(pointer_type):
    null = A.IdentifierNode("nullptr")
    null.annotations[NULL_POINTER] = pointer_type
    return null


class _NullPointers(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.parameters = parameter_types_by_call(program)
        # Shared arrays are pointers already.
        self.shared = shared_variable_names(program)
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
        return found if _is_pointer(found) else None

    def filled(self, value, wanted):
        """``value`` with its null pointers of the type ``wanted``."""
        if value is None or not _is_pointer(wanted):
            return value
        if is_null_pointer(value):
            return _null(wanted)
        if isinstance(value, A.TernaryOpNode):
            value.true_expr = self.filled(value.true_expr, wanted)
            value.false_expr = self.filled(value.false_expr, wanted)
            return value
        if isinstance(value, A.BinaryOpNode) and value.operator in ("+", "-"):
            value.left = self.filled(value.left, wanted)
            if value.operator == "+":
                value.right = self.filled(value.right, wanted)
            return value
        if (
            isinstance(value, _PLACES)
            and getattr(value, "name", None) not in self.shared
            and _is_array(self.scope.node_type(value))
        ):
            zero = A.LiteralNode(0, A.PrimitiveType("int"))
            return A.UnaryOpNode("&", A.ArrayAccessNode(value, zero))
        return value

    def fill(self, node, field, wanted, key=None):
        value = get_child(node, field, key)
        filled = self.filled(value, wanted)
        if filled is not value:
            set_child(node, field, key, filled)

    def test(self, node, field):
        """A condition: a pointer is compared with null."""
        value = get_child(node, field, None)
        found = self.pointer(value)
        if found is not None:
            set_child(node, field, None, A.BinaryOpNode(value, "!=", _null(found)))

    def visit_declaration(self, node):
        if node.initial_value is not None:
            self.fill(node, "initial_value", node.var_type)

    def visit(self, node):
        if isinstance(node, A.AssignmentNode):
            self.fill(node, "value", self.pointer(node.target))
        elif isinstance(node, A.ReturnNode):
            self.fill(node, "value", self.returned)
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("==", "!="):
            wanted = self.pointer(node.left) or self.pointer(node.right)
            self.fill(node, "left", wanted)
            self.fill(node, "right", wanted)
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("&&", "||"):
            self.test(node, "left")
            self.test(node, "right")
        elif isinstance(node, A.UnaryOpNode) and node.operator == "!":
            self.test(node, "operand")
        elif isinstance(node, A.FunctionCallNode):
            key = (call_name(node), len(node.arguments or []))
            for index, wanted in enumerate(self.parameters.get(key) or ()):
                self.fill(node, "arguments", wanted, index)
        elif getattr(node, "condition", None) is not None:
            self.test(node, "condition")


def _is_array(found):
    """Whether ``found`` is an array with a size: an array without one is a buffer, which Mojo output points to."""
    return isinstance(found, A.ArrayType) and found.size is not None


def _is_pointer(found):
    return isinstance(found, A.PointerType) or is_generic_pointer_type(found)
