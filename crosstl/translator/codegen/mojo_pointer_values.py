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
from ..semantics.pointer_places import PointerPlaces, is_pointer_type
from ..semantics.rewrite import get_child, set_child
from .generic_pointer_spaces import is_null_pointer

__all__ = ["NULL_POINTER", "type_pointer_values"]

NULL_POINTER = "mojo_null_pointer"


def type_pointer_values(program) -> None:
    """Annotate each ``nullptr`` of ``program`` with its type, and compare the pointers that conditions test."""
    _NullPointers(program).run_program()


def _null(pointer_type):
    null = A.IdentifierNode("nullptr")
    null.annotations[NULL_POINTER] = pointer_type
    return null


class _NullPointers(PointerPlaces):
    places = (A.IdentifierNode, *PointerPlaces.places)

    def __init__(self, program):
        super().__init__(program)
        # Shared arrays are pointers already.
        self.shared = shared_variable_names(program)

    def is_array(self, value):
        return getattr(value, "name", None) not in self.shared and super().is_array(
            value
        )

    def filled(self, value, wanted):
        """``value`` with its null pointers of the type ``wanted``."""
        if is_null_pointer(value) and is_pointer_type(wanted):
            return _null(wanted)
        return super().filled(value, wanted)

    def test(self, node, field):
        """A condition: a pointer is compared with null."""
        value = get_child(node, field, None)
        found = self.pointer(value)
        if found is not None:
            set_child(node, field, None, A.BinaryOpNode(value, "!=", _null(found)))

    def visit(self, node):
        super().visit(node)
        if isinstance(node, A.BinaryOpNode) and node.operator in ("==", "!="):
            wanted = self.pointer(node.left) or self.pointer(node.right)
            self.fill(node, "left", wanted)
            self.fill(node, "right", wanted)
        elif isinstance(node, A.BinaryOpNode) and node.operator in ("&&", "||"):
            self.test(node, "left")
            self.test(node, "right")
        elif isinstance(node, A.UnaryOpNode) and node.operator == "!":
            self.test(node, "operand")
        elif getattr(node, "condition", None) is not None:
            self.test(node, "condition")
