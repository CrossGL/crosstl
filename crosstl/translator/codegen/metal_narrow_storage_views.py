"""Narrow variables whose storage is read through a pointer in Metal output.

Metal output computes with 8- and 16-bit integers in 32-bit registers: a ``uchar`` local is a ``uint`` whose value is
wrapped where it is stored. That is invisible while the variable is only read and written by name. A pointer sees the
storage itself, so for ::

    constant uchar mask[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    constant uchar* bits = (constant uchar*)mask;

an array of ``uint`` puts three zero bytes between the elements and ``bits[1]`` reads 0 instead of 2. A variable whose
address is used therefore keeps the element type it was declared with:

* :func:`pointer_viewed_names` finds the variables of a body that a pointer cast views, or that a pointer is set to,
  also as one of the choices of ``?:`` or with a distance added.  An array of narrow scalars and a narrow scalar whose address is taken are declared with their own type.
* :func:`pointer_used_global_names` finds the program-scope arrays that are used other than by subscripting them,
  because a ``constant uchar*`` parameter or local keeps its declared width.
* :func:`storage_is_widened` tells the cast lowering that a variable is still in the widened form (a value parameter
  or a narrow vector), so that the cast is refused instead of reading other bytes.
"""

from __future__ import annotations

from ..ast import (
    ArrayAccessNode,
    ArrayLiteralNode,
    ArrayType,
    AssignmentNode,
    BinaryOpNode,
    IdentifierNode,
    MemberAccessNode,
    PointerReinterpretNode,
    PointerType,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from .array_utils import split_array_type_suffix

__all__ = [
    "narrow_scalar_storage_type",
    "narrow_vector_storage_type",
    "native_width_global_type",
    "native_width_local_declaration_ids",
    "pointed_names",
    "pointer_used_global_names",
    "pointer_viewed_names",
    "storage_is_widened",
]

_NARROW_SCALARS = frozenset({"char", "uchar", "short", "ushort"})


def narrow_scalar_storage_type(codegen, declared_type):
    """The MSL type of a narrow scalar or of an array of them, or ``None``."""
    base, suffix = split_array_type_suffix(
        codegen.type_name_string(declared_type) or ""
    )
    native = codegen.metal_native_narrow_bitcast_storage_type(base)
    return f"{native}{suffix}" if native in _NARROW_SCALARS else None


def pointed_names(codegen, source):
    """The names of the variables that the pointer value ``source`` may point into."""
    if isinstance(source, TernaryOpNode):
        return pointed_names(codegen, source.true_expr) | pointed_names(
            codegen, source.false_expr
        )
    if isinstance(source, BinaryOpNode) and source.op in ("+", "-"):
        return pointed_names(codegen, source.left) | pointed_names(
            codegen, source.right
        )
    if isinstance(source, ArrayLiteralNode):
        return set().union(*(pointed_names(codegen, item) for item in source.elements))
    name = codegen.assignment_target_root_name(source) if source is not None else None
    return set() if name is None else {name}


def _is_pointer(type_node):
    while isinstance(type_node, ArrayType):
        type_node = type_node.element_type
    return isinstance(type_node, PointerType)


def _array_rank(type_node):
    rank = 0
    while isinstance(type_node, ArrayType):
        type_node, rank = type_node.element_type, rank + 1
    return rank


def narrow_vector_storage_type(codegen, target):
    """The MSL type, such as ``ushort2``, of the narrow vector in memory that ``target`` designates, or ``None``.

    Values are computed as 32-bit vectors, which MSL does not convert to ``ushort2`` by itself, as it does for scalars.
    """
    declared = codegen.expression_result_type(target)
    if isinstance(declared, str):
        declared = declared.removeprefix("packed_")
    native = codegen.metal_native_narrow_bitcast_storage_type(declared)
    if native is None or native[-1] not in "234":
        return None
    while isinstance(target, (MemberAccessNode, ArrayAccessNode)):
        if isinstance(target, ArrayAccessNode):
            target = target.array_expr
            continue
        target = target.object_expr
        holder = codegen.member_lookup_type_name(codegen.expression_result_type(target))
        if holder in codegen.structs_by_name:
            return native
    if isinstance(target, IdentifierNode) and storage_is_widened(codegen, target.name):
        return None
    return native


def pointer_viewed_names(codegen, nodes, parameters=()):
    """Names of the variables whose storage a pointer cast or a pointer local in ``nodes`` views."""
    names, pointers = set(), {}
    for parameter in parameters:
        if _is_pointer(getattr(parameter, "param_type", None)):
            pointers[parameter.name] = 0
    for node in nodes:
        if isinstance(node, PointerReinterpretNode):
            names |= pointed_names(codegen, node.expression)
        elif isinstance(node, VariableNode) and _is_pointer(node.var_type):
            pointers[node.name] = _array_rank(node.var_type)
            names |= pointed_names(codegen, node.initial_value)
    for node in nodes:
        if not isinstance(node, AssignmentNode) or node.operator != "=":
            continue
        target, rank = node.target, 0
        while isinstance(target, ArrayAccessNode):
            target, rank = target.array_expr, rank + 1
        # A store through a pointer has one subscript more than the pointer's own.
        if isinstance(target, IdentifierNode) and pointers.get(target.name) == rank:
            names |= pointed_names(codegen, node.value)
    return names


def pointer_used_global_names(codegen, functions):
    """The names whose address ``functions`` take, and those they use other than as the array of a subscript.

    An array in the second set decays to a pointer to its elements.
    """
    subscripted, addressed, used = set(), set(), set()
    nodes = (
        node
        for function in functions
        for node in codegen.metal_render_walks.body_nodes_of_type(
            function, (ArrayAccessNode, IdentifierNode, UnaryOpNode)
        )
    )
    for node in nodes:
        if isinstance(node, ArrayAccessNode):
            subscripted.add(id(node.array_expr))
        elif isinstance(node, UnaryOpNode) and node.operator == "&":
            operand = node.operand
            while isinstance(operand, ArrayAccessNode):
                operand = operand.array_expr
            if isinstance(operand, IdentifierNode):
                addressed.add(operand.name)
        elif isinstance(node, IdentifierNode) and id(node) not in subscripted:
            # The walk visits a subscript before the array in it.
            used.add(node.name)
    return addressed, used


def native_width_global_type(codegen, name, declared_type, is_array):
    """The narrow type a program-scope constant keeps because a pointer sees its storage, or ``None``."""
    addressed, used = codegen.metal_pointer_used_globals
    if name not in addressed and not (is_array and name in used):
        return None
    native = narrow_scalar_storage_type(codegen, declared_type)
    if native is not None:
        codegen.metal_native_width_globals.add(name)
    return native


def native_width_local_declaration_ids(codegen, func):
    """Identities of the narrow locals of ``func`` that a pointer cast or a pointer local views."""
    nodes = codegen.metal_render_walks.body_nodes_of_type(
        func, (AssignmentNode, PointerReinterpretNode, VariableNode)
    )
    parameters = getattr(func, "parameters", None) or ()
    viewed = pointer_viewed_names(codegen, nodes, parameters)
    if not viewed:
        return set()
    return {
        id(node)
        for node in nodes
        if isinstance(node, VariableNode)
        and node.name in viewed
        and not isinstance(node.var_type, PointerType)
        and narrow_scalar_storage_type(codegen, node.var_type) is not None
    }


def storage_is_widened(codegen, name):
    """Whether variable ``name`` holds a narrow integer or vector in a wider one, so that its bytes differ."""
    if name in codegen.current_metal_native_width_names:
        return False
    declared = codegen.local_variable_types.get(name)
    if declared is None:
        declared = codegen.metal_program_scope_value_global_types.get(name)
        if declared is None or name in codegen.metal_native_width_globals:
            return False
    elif codegen.current_address_space_variables.get(name, "thread") != "thread":
        return False
    text = codegen.type_name_string(declared) or ""
    if "*" in text or "&" in text:
        return False
    base, _suffix = split_array_type_suffix(text)
    return codegen.metal_native_narrow_bitcast_storage_type(base) is not None
