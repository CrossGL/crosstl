"""Kernels that write wider numbers into a buffer of bytes, such as ``((device float*)(dst + offset))[i] = x;``.

HLSL and GLSL output hold each element of a buffer of 8- or 16-bit numbers in 32 bits of its own, where no ``float`` can
be stored. Their generators refuse such a write after they have written most of the program, and the program is then
imported again with its buffers as words (:mod:`.word_view_fallback`). ``ggml`` and ``candle`` pass every tensor as
``device char*``, so :func:`writes_wide_numbers` finds the write in the kernel itself before the first attempt.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.pointer_reinterpret import scalar_storage_layout
from .hub_types import element_type_node
from .scoped_walk import parameter_type

__all__ = ["writes_wide_numbers"]

_NUMBERS = (A.PrimitiveType, A.VectorType)


def _width(type_node):
    """The bytes of a number, or of the components of a vector; ``None`` for anything else."""
    if isinstance(type_node, A.VectorType):
        type_node = type_node.element_type
    layout = scalar_storage_layout(str(getattr(type_node, "name", "") or ""))
    return layout and layout.byte_width


def _narrow_buffers(entry):
    names = set()
    for parameter in entry.parameters or []:
        declared = parameter_type(parameter)
        name = str(getattr(declared, "name", "") or "")
        element = element_type_node(declared)
        if (
            (name == "RWStructuredBuffer" or isinstance(declared, A.PointerType))
            and not isinstance(element, A.VectorType)
            and _width(element) in (1, 2)
        ):
            names.add(parameter.name)
    return names


def _root(pointer):
    """The name that ``pointer`` moves from, and whether it is cast to a pointer to wide numbers on the way."""
    wide = False
    while True:
        if isinstance(pointer, A.PointerReinterpretNode):
            target = pointer.target_type
            pointee = getattr(target, "pointee_type", None)
            if not wide:
                wide = isinstance(pointee, _NUMBERS) and _width(pointee) == 4
            pointer = pointer.expression
        elif isinstance(pointer, A.BinaryOpNode) and pointer.operator in ("+", "-"):
            pointer = pointer.left
        elif isinstance(pointer, A.IdentifierNode):
            return pointer.name, wide
        else:
            return None, False


def _written_pointer(node):
    """The pointer whose element the assignment ``node`` writes, whole or in part."""
    target = node.target
    while isinstance(target, A.MemberAccessNode):
        target = target.object
    if isinstance(target, A.UnaryOpNode) and target.operator == "*":
        return target.operand
    return target.array if isinstance(target, A.ArrayAccessNode) else None


def writes_wide_numbers(entry) -> bool:
    """Whether the kernel ``entry`` writes 32-bit numbers through one of its buffers of 8- or 16-bit numbers."""
    body = getattr(entry, "body", None)
    buffers = _narrow_buffers(entry) if isinstance(body, A.BlockNode) else None
    if not buffers:
        return False
    declared, writes = {}, []
    for node in body.walk():
        if isinstance(node, A.VariableNode):
            # A name that stands for two variables is not followed.
            declared[node.name] = None if node.name in declared else node
        elif isinstance(node, A.AssignmentNode):
            writes.append(node)
    buffers.difference_update(declared)
    for node in writes:
        name, wide = _root(_written_pointer(node))
        local = declared.get(name)
        if (
            not wide
            and local is not None
            and isinstance(local.var_type, A.PointerType)
            and isinstance(local.var_type.pointee_type, _NUMBERS)
            and _width(local.var_type.pointee_type) == 4
        ):
            name, wide = _root(local.initial_value)
        if wide and name in buffers:
            return True
    return False
