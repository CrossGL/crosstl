"""Mojo spellings of CrossGL pointer dereference (``*p``), pointer member access (``p->m``) and address-of (``&p[i]``).

Mojo has no prefix dereference operator, since a prefix ``*`` unpacks arguments, and no ``->``. An
``UnsafePointer`` is dereferenced with an empty subscript, so ``*p`` is written ``p[]`` and ``p->m`` is written
``p[].m``, which is ``(*p).m`` in C. ``&x`` is written ``UnsafePointer(to=x)``.
"""

from ..ast import (
    ArrayAccessNode,
    BinaryOpNode,
    IdentifierNode,
    MemberAccessNode,
    PointerAccessNode,
    PointerReinterpretNode,
    UnaryOpNode,
)
from ..refusals import MojoRefusal
from ..unhandled import UNHANDLED
from .c_family_operands import postfix_operand
from .mojo_arithmetic_conversions import mojo_scalar_kind
from .mojo_shared_memory import accessed_pointer
from .pointer_reinterpret import (
    PointerReinterpretationError,
    addresses_one_variable,
)

__all__ = ["MojoPointerExpressionMixin"]


def _dereference(pointer_expr):
    """The CrossGL node ``*pointer_expr``."""
    return UnaryOpNode("*", pointer_expr)


def _pointee_member(expr):
    """The CrossGL node ``(*p).m`` for the pointer member access ``p->m``."""
    return MemberAccessNode(_dereference(expr.pointer_expr), expr.member)


def _advanced(pointer, index):
    """The Mojo code of ``pointer + index``."""
    return pointer if index == "0" else f"({pointer} + {index})"


class MojoPointerExpressionMixin:
    """Dereference, address-of and pointer member access members of ``MojoCodeGen.generate_expression``."""

    def generate_mojo_dereference_expression(self, expr):
        """``*p`` as ``p[]``, refusing an operand whose known type is not a pointer."""
        operand_type = self.expression_result_type(expr.operand)
        if operand_type is not None and self.pointer_element_type(operand_type) is None:
            raise MojoRefusal(
                f"Mojo dereference: operand of type {operand_type} is not a pointer, "
                "and Mojo dereferences only a pointer, with p[]"
            )
        return f"{postfix_operand(accessed_pointer(self.generate_expression(expr.operand)))}[]"

    def generate_mojo_address_of_expression(self, expr):
        """``&p[i]`` of a pointer ``p`` as ``p + i``, and the address of a variable or of its struct member.

        Mojo has no address-of operator. An element of a pointer has the address ``p + i``. ``UnsafePointer(to=x)``
        points to a variable, and ``as_unsafe_any_origin`` gives it the origin that CrossGL pointers are declared
        with, which also keeps the variable alive while it is used. The elements of an array follow each other from the
        array's own address. A component of a vector and a module constant have no address in Mojo, so those are
        refused.
        """
        operand = expr.operand
        if isinstance(operand, ArrayAccessNode):
            base_type = self.expression_result_type(operand.array)
            if self.pointer_element_type(base_type) is not None:
                base = self.generate_expression(operand.array)
                index = self.generate_expression(operand.index)
                return _advanced(base, index)
            first = self.mojo_first_element(operand.array, base_type)
            if first is not None:
                return _advanced(first, self.generate_expression(operand.index))
        if self.is_mojo_addressable(operand):
            return f"UnsafePointer(to={self.generate_expression(operand)}).as_unsafe_any_origin()"
        raise MojoRefusal(
            "Mojo address-of: only a pointer element, &p[i], a local variable and a struct member of either have an "
            "address in Mojo"
        )

    def mojo_first_element(self, array, array_type):
        """The address of the first element of a variable or member ``array``, or ``None``."""
        element = self.array_element_type(array_type)
        if element is None:
            return None
        if self.is_mojo_addressable(array):
            address = f"UnsafePointer(to={self.generate_expression(array)})"
        elif isinstance(array, ArrayAccessNode):
            outer = self.expression_result_type(array.array)
            first = self.mojo_first_element(array.array, outer)
            if first is None:
                return None
            address = _advanced(first, self.generate_expression(array.index))
        else:
            return None
        return f"{address}.bitcast[{self.map_type(element)}]().as_unsafe_any_origin()"

    def is_mojo_addressable(self, expr):
        """Whether ``expr`` names a variable, or a struct member of one or of what a pointer points to."""
        if isinstance(expr, IdentifierNode):
            return (
                self.expression_result_type(expr) is not None
                and expr.name not in self.mojo_module_constant_names
            )
        if isinstance(expr, PointerAccessNode):
            return True
        if isinstance(expr, UnaryOpNode):
            return self.map_operator(expr.op) == "*"
        if isinstance(expr, MemberAccessNode):
            owner = self.expression_result_type(expr.object)
            return self.is_struct_type_name(owner) and self.is_mojo_addressable(
                expr.object
            )
        if isinstance(expr, ArrayAccessNode):
            base_type = self.expression_result_type(expr.array)
            return self.pointer_element_type(base_type) is not None
        return False

    def mojo_pointer_first(self, expr):
        """``n + p`` as ``p + n``: a Mojo pointer has an ``__add__`` and an integer has none that takes a pointer."""
        if expr.op == "+" and self.is_pointer_type_name(
            self.expression_result_type(expr.right)
        ):
            return BinaryOpNode(expr.right, "+", expr.left)
        return expr

    def generate_mojo_pointer_access_expression(self, expr):
        """``p->m`` as the member access ``p[].m`` on the dereferenced pointer."""
        return self.generate_mojo_member_access_expression(_pointee_member(expr))

    def mojo_pointer_expression_result_type(self, expr):
        """The pointee type of ``*p`` or the member type of ``p->m``, or ``UNHANDLED`` for any other node."""
        if isinstance(expr, PointerAccessNode):
            return self.expression_result_type(_pointee_member(expr))
        if isinstance(expr, UnaryOpNode) and self.map_operator(expr.op) == "*":
            return self.pointer_element_type(self.expression_result_type(expr.operand))
        if isinstance(expr, UnaryOpNode) and self.map_operator(expr.op) == "&":
            return self.mojo_address_type(expr.operand)
        if isinstance(expr, PointerReinterpretNode):
            return self.convert_type_node_to_string(expr.target_type)
        return UNHANDLED

    def generate_mojo_pointer_view(self, expr):
        """``(T*)p`` as ``p.bitcast[T]()``, where Mojo lays out both element types as CrossGL does."""
        source = self.expression_result_type(expr.expression)
        view = self.convert_type_node_to_string(expr.target_type)
        # Three components of a variable lie together, and no other vector follows them.
        lanes = (2, 3, 4) if addresses_one_variable(expr.expression) else (2, 4)
        if not (self.is_plain_pointee(source, lanes) and self.is_plain_pointee(view)):
            raise PointerReinterpretationError(
                "mojo does not implement storage-backed pointer reinterpretation",
                source_type=source,
                target_type=self.pointer_element_type(view),
                target_backend="mojo",
                reason="target-lowering-unavailable",
                source_location=getattr(expr, "source_location", None),
            )
        pointer = self.generate_expression(expr.expression, view)
        element = self.map_type(self.pointer_element_type(view))
        return f"{postfix_operand(pointer)}.bitcast[{element}]()"

    def is_plain_pointee(self, type_name, lanes=(2, 4)):
        """Whether ``type_name`` is a pointer to a number or to a vector of as many components as ``lanes`` has."""
        element = self.pointer_element_type(type_name)
        if element is None or self.is_struct_type_name(element):
            return False
        vector = self.vector_type_info(element)
        if vector is not None:
            return int(vector[1]) in lanes and vector[0] != "DType.bool"
        return mojo_scalar_kind(self, element) is not None

    def mojo_address_type(self, operand):
        """The pointer type of ``&operand``: that of ``p`` for ``&p[i]``, which also names the address space."""
        if isinstance(operand, ArrayAccessNode):
            base_type = self.expression_result_type(operand.array)
            if self.pointer_element_type(base_type) is not None:
                return base_type
        pointee = self.expression_result_type(operand)
        return None if pointee is None else f"{pointee}*"
