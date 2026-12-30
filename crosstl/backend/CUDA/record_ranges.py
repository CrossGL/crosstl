"""Loops over the elements of a structure, ``for (auto& x : a)`` with member functions ``begin`` and ``end``.

C++ writes such a loop with the pointers that the two functions return ([stmt.ranged]). Where they return a member,
or a pointer that it holds, and that plus a count, :func:`lower_record_ranges` writes the loop over that member: an
array of as many elements is what the loop goes over, and any other one is read at an index below the count. So is an
array whose elements the loop writes through a reference, since CrossGL's ``for x in a`` copies each element.

A loop over a brace list, ``for (float x : {a, b})``, goes over an array with those values. A list of pointers has no
array that every target can hold, so its body is written once for each of them.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    ArrayAccessNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    ContinueNode,
    DesignatedInitializerNode,
    DoWhileNode,
    ForNode,
    FunctionNode,
    InitializerListNode,
    MemberAccessNode,
    RangeForNode,
    ReturnNode,
    SwitchNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)
from .keyword_renames import source_identifier_names
from .record_types import RecordTypes, walk
from .std_array_types import extents_spelling

# The first extent, which is the outer one.
_EXTENT = re.compile(r"\[\s*(\w+)\s*\]")

_LOOPS = (ForNode, RangeForNode, WhileNode, DoWhileNode)

__all__ = ["lower_record_ranges", "returns_pointer"]


def returns_pointer(function):
    """Whether ``function`` returns a pointer that its one statement computes."""
    body = function.body if isinstance(function.body, list) else [function.body]
    return (
        str(function.return_type or "").rstrip().endswith("*")
        and len(body) == 1
        and isinstance(body[0], ReturnNode)
        and body[0].value != "this"
    )


def lower_record_ranges(program):
    """Write the loops over structures in ``program`` as loops over their elements."""
    functions = [
        function
        for name in ("functions", "kernels", "statements")
        for function in getattr(program, name, None) or []
        if isinstance(function, FunctionNode)
    ]
    # A loop may be in a member function only.
    if not any(
        isinstance(node, RangeForNode)
        for node in walk([functions, getattr(program, "structs", None) or []])
    ):
        return
    types, used = RecordTypes(program), set(source_identifier_names(program))
    owned = [(function, None) for function in functions]
    for owner, methods in types.methods.items():
        owned.extend((method, owner) for method in methods)
    for function, owner in owned:
        scope = types.scope(function, owner)
        for node in list(walk(function.body)):
            for field, value in list(getattr(node, "__dict__", {}).items()):
                _lower_in(value, node, field, types, scope, used)
        _lower_in(function.body, function, "body", types, scope, used)


def _lower_in(value, node, field, types, scope, used):
    if isinstance(value, RangeForNode):
        setattr(node, field, _lowered(value, types, scope, used))
    elif isinstance(value, list):
        value[:] = [
            (
                _lowered(item, types, scope, used)
                if isinstance(item, RangeForNode)
                else item
            )
            for item in value
        ]


def _returned(types, record, name):
    """The expression that the member function ``name()`` of ``record`` returns, or ``None``."""
    found = [
        method
        for method in types.methods.get(record, [])
        if str(method.name) == name and not method.params and returns_pointer(method)
    ]
    if not found:
        return None
    body = found[0].body
    return (body[0] if isinstance(body, list) else body).value


def _start_and_count(value):
    """The pointer and the count of ``items + n``, ``&items[n]`` and ``items``."""
    if isinstance(value, BinaryOpNode) and value.op == "+":
        return value.left, value.right
    if (
        isinstance(value, UnaryOpNode)
        and value.op == "&"
        and isinstance(value.operand, ArrayAccessNode)
    ):
        return value.operand.array, value.operand.index
    return value, "0"


def _member(value, fields):
    """The member that ``items`` or ``this->items`` names."""
    if isinstance(value, MemberAccessNode) and value.object == "this":
        value = value.member
    return value if isinstance(value, str) and value in fields else None


def _lowered(node, types, scope, used):
    """``node``, or the loop over the elements of the structure or the array that it goes over."""
    if isinstance(node.iterable, InitializerListNode):
        return _over_list(node, types, scope, used)
    if any(
        not isinstance(item, (str, MemberAccessNode, ArrayAccessNode))
        for item in walk(node.iterable)
    ):
        return node
    given = str(types.type_of(node.iterable, scope) or "")
    record = types.record_of(given)
    if record is None:
        extent = _EXTENT.search(extents_spelling(given))
        element = types.element(given)
        if extent is None or not (
            "&" in str(node.vtype) or _is_converted(node, element)
        ):
            return node
        return _indexed(node, node.iterable, element, extent[1], used)
    fields = types.fields.get(record, {})
    first, start = _start_and_count(_returned(types, record, "begin"))
    last, count = _start_and_count(_returned(types, record, "end"))
    member = _member(first, fields)
    if member is None or str(start) != "0" or _member(last, fields) != member:
        return node
    items = MemberAccessNode(copy.deepcopy(node.iterable), member)
    if _member(count, fields) is not None:
        count = MemberAccessNode(copy.deepcopy(node.iterable), _member(count, fields))
    elif not isinstance(count, (str, int)):
        return node
    extent = _EXTENT.search(str(fields[member]))
    if extent and extent[1] == str(count) and not _is_written_through(node):
        node.iterable = items
        return node
    return _indexed(node, items, types.element(fields[member]), count, used)


def _over_list(node, types, scope, used):
    """The loop ``node`` over a brace list as one over an array, or as its body for each pointer of the list."""
    values = list(node.iterable.elements)
    if not values or any(
        isinstance(value, (InitializerListNode, DesignatedInitializerNode))
        for value in values
    ):
        return node
    declared = re.sub(r"\bconst\b|&", " ", str(node.vtype)).split()
    if "auto" in declared:
        # Every value of the list has one type ([temp.deduct.call]).
        given = types.type_of(values[0], scope)
        if given is None:
            return node
        vtype = str(given).replace("&", "").strip()
    else:
        vtype = str(node.vtype).replace("&", "").strip()
    body = node.body if isinstance(node.body, list) else [node.body]
    if "*" in vtype:
        if _leaves_loop(body):
            return node
        return BlockNode(
            [BlockNode(_for_pointer(vtype, node.name, value, body)) for value in values]
        )
    items = _unused("cgl_items", used)
    array = VariableNode(f"{vtype}[{len(values)}]", items, node.iterable)
    return BlockNode([array, _indexed(node, items, vtype, str(len(values)), used)])


def _for_pointer(vtype, name, value, body):
    """``body`` for the pointer ``value``, named directly where the body only reads through ``name``."""
    if isinstance(value, UnaryOpNode) and value.op == "&":
        target = value.operand
        fixed = all(
            isinstance(node, (MemberAccessNode, ArrayAccessNode))
            for node in walk(target)
        )
        direct = _through(copy.deepcopy(body), name, target) if fixed else None
        if direct is not None:
            return direct
    return [VariableNode(vtype, name, value), *copy.deepcopy(body)]


def _through(value, name, target):
    """``value`` with ``target`` for ``*name`` and ``name->``, or ``None`` where it uses ``name`` in another way."""
    if isinstance(value, str):
        return None if re.search(rf"\b{re.escape(name)}\b", value) else value
    if isinstance(value, (list, tuple)):
        items = [_through(item, name, target) for item in value]
        if any(new is None and old is not None for new, old in zip(items, value)):
            return None
        return type(value)(items)
    if (
        isinstance(value, UnaryOpNode)
        and value.op == "*"
        and value.operand == name
        and not getattr(value, "is_postfix", False)
    ):
        return copy.deepcopy(target)
    if isinstance(value, MemberAccessNode) and value.object == name:
        if not value.is_pointer:
            return None
        return MemberAccessNode(copy.deepcopy(target), value.member)
    if hasattr(value, "__dict__"):
        for field, item in list(vars(value).items()):
            if item is None or field.startswith("source_"):
                continue
            new = _through(item, name, target)
            if new is None:
                return None
            setattr(value, field, new)
    return value


def _leaves_loop(value, in_switch=False):
    """Whether ``value`` holds a ``break`` or ``continue`` of the loop around it."""
    if isinstance(value, (list, tuple)):
        return any(_leaves_loop(item, in_switch) for item in value)
    if isinstance(value, ContinueNode) or (
        isinstance(value, BreakNode) and not in_switch
    ):
        return True
    if isinstance(value, _LOOPS) or not hasattr(value, "__dict__"):
        return False
    in_switch = in_switch or isinstance(value, SwitchNode)
    return any(_leaves_loop(item, in_switch) for item in vars(value).values())


def _unused(name, used):
    while name in used:
        name += "_"
    used.add(name)
    return name


def _is_converted(node, element):
    """Whether the variable of the loop ``node`` has another type than ``element``, that of what it goes over."""
    declared = set(re.sub(r"[&*]", " ", str(node.vtype)).split()) - {"const"}
    return "auto" not in declared and declared != set(str(element).split()) - {"const"}


def _is_written_through(node):
    """Whether the variable of the loop ``node`` is a reference that can write, for which no copy can stand."""
    return "&" in str(node.vtype) and "const" not in str(node.vtype).split()


def _indexed(node, items, vtype, count, used):
    """The loop ``node`` with an index below ``count`` into ``items``, whose elements have the type ``vtype``."""
    index = _unused("cgl_index", used)
    declared = str(node.vtype)
    if "auto" in declared.split() or declared.startswith("auto"):
        declared = declared.replace("auto", str(vtype))
    elif not _is_written_through(node) and _is_converted(node, vtype):
        # A constant reference to a value of another type names a converted copy.
        declared = declared.replace("&", "").strip()
    body = node.body if isinstance(node.body, list) else [node.body]
    element = VariableNode(declared, node.name, ArrayAccessNode(items, index))
    loop = ForNode(
        VariableNode("int", index, "0"),
        BinaryOpNode(index, "<", count),
        UnaryOpNode("++", index),
        [element, *body],
    )
    loop.loop_attribute = node.loop_attribute
    return loop
