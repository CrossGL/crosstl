"""Threadgroup variables that a pointer of another type reads or writes, as arrays of one element.

``threadgroup Item s; ((threadgroup float*)&s)[i]`` reads the bytes of one structure in group memory. Targets without
pointers write such an access on the 32-bit words of a group memory array (:mod:`.memory_pointers`), and other threads
may use the rest of the structure meanwhile, so no copy will do. This pass makes ``s`` an array, ``threadgroup Item
s[1]``, and each use of it ``s[0]``.
"""

from __future__ import annotations

from collections import Counter

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slot_list, child_values, get_child, set_child

__all__ = ["declare_viewed_shared_objects"]

_NATIVE_POINTERS = frozenset({"", "cgl", "crossgl", "cuda", "hip", "metal"})
_SHARED = frozenset({"threadgroup", "workgroup", "groupshared"})


def _nodes(root):
    pending = [root]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(child_values(node))


def _is_shared(node, qualifiers):
    return str(getattr(node, "address_space", None) or "").lower() in _SHARED or bool(
        _SHARED & {str(q).lower() for q in qualifiers or ()}
    )


def _addressed_name(node):
    """The variable whose address, or whose element's or member's, ``node`` takes or a call receives."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "&":
        node = node.operand
    while not isinstance(node, A.IdentifierNode):
        node = getattr(node, "object_expr", None) or getattr(node, "array_expr", None)
        if node is None:
            return None
    return node.name


def _int(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def declare_viewed_shared_objects(program, target) -> None:
    """Declare the group memory objects that ``program`` may read through another type as arrays of one element."""
    if str(target or "").lower() in _NATIVE_POINTERS:
        return
    functions = [f for f in iter_functions(program) if f.body is not None]
    if not any(
        isinstance(node, A.PointerReinterpretNode) and _is_shared(node.target_type, ())
        for function in functions
        for node in _nodes(function.body)
    ):
        return
    for function in functions:
        _declare(function)


def _declare(function):
    declared = Counter(p.name for p in function.parameters or [])
    objects, addressed = {}, set()
    for node in _nodes(function.body):
        if isinstance(node, A.VariableNode):
            declared[node.name] += 1
            if (
                _is_shared(node, node.qualifiers)
                and not isinstance(
                    node.var_type, (A.ArrayType, A.PointerType, A.ReferenceType)
                )
                and "atomic" not in str(getattr(node.var_type, "name", ""))
            ):
                objects[node.name] = node
        elif isinstance(node, A.UnaryOpNode) and node.operator == "&":
            addressed.add(_addressed_name(node))
        elif isinstance(node, A.FunctionCallNode):
            addressed.update(_addressed_name(a) for a in node.arguments or [])
    names = {n for n in objects if declared[n] == 1 and n in addressed}
    if not names:
        return
    for name in names:
        node = objects[name]
        node.var_type = A.ArrayType(node.var_type, _int(1))
    for parent in list(_nodes(function.body)):
        for field, key in child_slot_list(parent):
            child = get_child(parent, field, key)
            if isinstance(child, A.IdentifierNode) and child.name in names:
                set_child(parent, field, key, A.ArrayAccessNode(child, _int(0)))
