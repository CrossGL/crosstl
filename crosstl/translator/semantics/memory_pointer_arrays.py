"""Local arrays of pointers into one buffer, as arrays of the offsets the pointers have in it.

A kernel that reads several rows keeps a pointer to each:

.. code-block:: c

    device const float* rows[8];                                    int rows_at[8];
    rows[j] = (device const float*)(src + offsets[j]);              rows_at[j] = int(offsets[j]);
    sum += rows[j][i];                                              sum += ((device const float*)(src + rows_at[j]))[i];

:mod:`.memory_pointers` then writes the pointer that is left as the memory it points into and an index. An array whose
elements point into different variables, or that is used as a whole, stays as it is.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from .compute_entry_values import _global_names, _unique
from .memory_places import is_zero_literal
from .rewrite import call, child_slots, get_child, set_child

__all__ = ["index_pointer_arrays"]


def index_pointer_arrays(program):
    """Write the local pointer arrays of ``program`` that point into one buffer each as offsets."""
    for function in program_function_nodes(program):
        body = getattr(function, "body", None)
        if not isinstance(body, A.BlockNode):
            continue
        nodes = list(function_body_nodes(function))
        declared = [node for node in nodes if isinstance(node, A.VariableNode)]
        names = [node.name for node in declared]
        fixed = {
            parameter.name
            for parameter in function.parameters or []
            if parameter.name not in names
        } - _written_names(nodes)
        for declaration in declared:
            if _is_pointer_array(declaration) and names.count(declaration.name) == 1:
                _index_array(program, body, nodes, declaration, fixed)


def _is_pointer_array(declaration):
    declared = declaration.var_type
    return (
        isinstance(declared, A.ArrayType)
        and isinstance(declared.element_type, A.PointerType)
        and declared.size is not None
        and declaration.initial_value is None
    )


def _written_names(nodes):
    """The variables that ``nodes`` assign or step."""
    written = set()
    for node in nodes:
        target = None
        if isinstance(node, A.AssignmentNode):
            target = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            target = node.operand
        if isinstance(target, A.IdentifierNode):
            written.add(target.name)
    return written


def _element_of(node, name):
    """Whether ``node`` is an element of the array ``name``."""
    return (
        isinstance(node, A.ArrayAccessNode)
        and isinstance(node.array_expr, A.IdentifierNode)
        and node.array_expr.name == name
    )


def _split(value, fixed):
    """``(casts, base, offset)`` of a pointer ``(cast)(base + offset)``, or ``None``."""
    cast = value.target_type if isinstance(value, A.PointerReinterpretNode) else None
    if cast is not None:
        value = value.expression
    base, terms = value, []
    while isinstance(base, A.BinaryOpNode) and base.operator in ("+", "-"):
        terms.append((base.operator, base.right))
        base = base.left
    root = base.expression if isinstance(base, A.PointerReinterpretNode) else base
    if not isinstance(root, A.IdentifierNode) or root.name not in fixed:
        return None
    offset = None
    for operator, term in reversed(terms):
        term = call("int", [term])
        if offset is not None:
            offset = A.BinaryOpNode(offset, operator, term)
        else:
            offset = term if operator == "+" else A.UnaryOpNode("-", term)
    return cast, base, offset or A.LiteralNode(0, A.PrimitiveType("int"))


def _index_array(program, body, nodes, declaration, fixed):
    name = declaration.name
    elements = [node for node in nodes if _element_of(node, name)]
    mentions = [
        node
        for node in nodes
        if isinstance(node, A.IdentifierNode) and node.name == name
    ]
    stores = [
        node
        for node in nodes
        if isinstance(node, A.AssignmentNode) and _element_of(node.target, name)
    ]
    changed = any(
        isinstance(node, A.UnaryOpNode)
        and node.operator in ("&", "++", "--")
        and _element_of(node.operand, name)
        for node in nodes
    )
    if changed or len(mentions) != len(elements) or not stores:
        return
    pointers = [_split(store.value, fixed) for store in stores]
    if any(
        store.operator != "=" or pointer is None
        for store, pointer in zip(stores, pointers)
    ) or any(repr(pointer[:2]) != repr(pointers[0][:2]) for pointer in pointers[1:]):
        return
    cast, base, _offset = pointers[0]
    taken = _global_names(program) | {getattr(node, "name", None) for node in nodes}
    offsets = _unique(f"{name}_at", taken)
    integer = A.PrimitiveType("int")
    declaration.name = offsets
    offsets_type = A.ArrayType(integer, declaration.var_type.size)
    set_child(declaration, "var_type", None, offsets_type)
    declaration.qualifiers, declaration.is_mutable = [], True
    targets = {id(store.target) for store in stores}
    for store, pointer in zip(stores, pointers):
        set_child(store, "value", None, pointer[2])

    def pointer_at(element):
        moved = A.BinaryOpNode(copy.deepcopy(base), "+", element)
        return (
            moved
            if cast is None
            else A.PointerReinterpretNode(moved, copy.deepcopy(cast))
        )

    def subscripted(node):
        """Write ``pointers[k][i]`` as ``base[offsets[k] + int(i)]``: a generator cannot subscript a sum."""
        node.array_expr.array_expr.name = offsets
        place = node.array_expr
        if not is_zero_literal(node.index_expr):
            place = A.BinaryOpNode(place, "+", call("int", [node.index_expr]))
        set_child(node, "array_expr", None, copy.deepcopy(base))
        set_child(node, "index_expr", None, place)

    def rewrite(node):
        if (
            cast is None
            and isinstance(node, A.ArrayAccessNode)
            and _element_of(node.array_expr, name)
        ):
            subscripted(node)
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            rewrite(child)
            if _element_of(child, name):
                child.array_expr.name = offsets
                if id(child) not in targets:
                    set_child(node, field, key, pointer_at(child))

    rewrite(body)
