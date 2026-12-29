"""Buffers that end in an array of open length, which Metal declares with one element.

Metal has no ``float values[];``. SPIRV-Cross and naga write the last member of such a buffer with one element, and the
program reads past it::

    struct Particles { uint count; float values[1]; };
    kernel void main0(device Particles& particles [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        particles.values[i] += 1.0;
    }

CrossGL kept the array of one element. WGSL then reads the first element for every ``i``, and HLSL, GLSL and SPIR-V
leave the value open.

:func:`point_trailing_arrays` makes a pointer of each reference to such a buffer, and finds the elements by their
place in it: ``((device float*)((device uchar*)particles + 4))[i]``. A buffer that holds nothing else is a pointer to
its elements, ``device float* particles`` and ``particles[i]``.

An array is open when the program uses an index that isn't ``0`` or takes its address. One element is right for the
others.
"""

from __future__ import annotations

import re
from typing import Any

from .MetalAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    UnaryOpNode,
    VariableNode,
)
from .reference_arrays import _name, _put, _slots

__all__ = ["point_trailing_arrays"]

_BUFFER_SPACES = frozenset({"constant", "device"})
_NAME_FIELDS = frozenset({"name", "member", "method", "vtype"})
_ZERO_RE = re.compile(r"(?:0+|0[xX]0+)[uUlL]*")


class _Tail:
    """The last member of a structure, an array that is declared with one element."""

    def __init__(self, struct, member, element, alone):
        self.struct = struct
        self.member = member
        self.element = element
        self.alone = alone
        self.is_open = False
        self.offset = None


def _data_members(struct):
    return [
        member
        for member in getattr(struct, "members", None) or []
        if isinstance(member, VariableNode)
        and "static" not in {str(q) for q in member.qualifiers or []}
    ]


def _extent(converter, size):
    text = size if isinstance(size, str) else converter.format_array_extent(size)
    return converter.evaluate_concrete_array_extent(text)


def _tail(converter, struct):
    """The :class:`_Tail` of ``struct``, or ``None`` when it doesn't end in an array of one element."""
    members = _data_members(struct)
    if not members or getattr(struct, "aggregate_kind", None) == "union":
        return None
    member = members[-1]
    element = str(member.vtype or "").strip()
    if not element or element[-1] in "*&" or getattr(member, "attributes", None):
        return None
    sizes = list(member.array_sizes or [])
    if sizes and sizes[0] is None:
        return None
    if not sizes:
        parts = converter.metal_array_type_parts(converter.resolve_type_alias(element))
        if parts is None:
            return None
        element, sizes = parts[0], [parts[1]]
    if _extent(converter, sizes[0]) != 1:
        return None
    for size in reversed(sizes[1:]):
        extent = _extent(converter, size)
        if not isinstance(extent, int):
            return None
        element = f"array<{element}, {extent}>"
    return _Tail(struct, member.name, element, len(members) == 1)


def _offset(converter, tail):
    """The number of bytes in front of the array, or ``None`` when the layout isn't known."""
    offset = 0
    for member in _data_members(tail.struct):
        layout = converter.metal_struct_member_layout(
            member, {tail.struct.name}, tail.struct.name
        )
        if layout is None:
            return None
        size, alignment = layout
        offset = converter.align_metal_layout_offset(offset, alignment)
        if member.name == tail.member:
            return offset
        offset += size
    return None


class _Function:
    """The references and pointers to structures with a tail that a function declares."""

    def __init__(self, function, converter, tails):
        self.function = function
        self.references = {}  # name -> (tail, declaration)
        self.pointers = {}
        self.uses = []  # (owner, container, key, node) of each child
        self.owners = {}  # id(node) -> owner
        self.initialized = {}  # id(declaration) -> assignment
        self.hidden = set()
        declared = set()
        self._walk([function.params, function.body], None, set())
        for _owner, _container, _key, node in self.uses:
            if not isinstance(node, VariableNode) or not str(node.vtype or "").strip():
                continue
            if node.name in declared:
                self.hidden.add(node.name)
            declared.add(node.name)
            text = str(node.vtype).strip()
            tail = tails.get(converter.resolve_type_alias(text.rstrip("*& ")))
            spaces = set(converter.effective_declaration_qualifiers(node))
            if tail is None or not spaces & _BUFFER_SPACES:
                continue
            if text.endswith("&") and not node.array_sizes:
                self.references[node.name] = (tail, node)
            elif text.endswith("*"):
                self.pointers[node.name] = (tail, node)

    def _walk(self, node, owner, seen):
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, AssignmentNode) and isinstance(node.left, VariableNode):
            self.initialized[id(node.left)] = node
        if not isinstance(node, (list, tuple, dict)):
            owner = node
        for container, key, child in _slots(node):
            self.uses.append((owner, container, key, child))
            self.owners[id(child)] = owner
            self._walk(child, owner, seen)

    def buffer(self, node):
        """``(tail, declaration, pointer)`` of the structure that ``node`` names in a buffer, else ``None``."""
        name = _name(node)
        if name in self.references:
            return (*self.references[name], node)
        if isinstance(node, UnaryOpNode) and node.op == "*":
            return self.pointed(node.operand)
        return None

    def pointed(self, node):
        """:meth:`buffer` for a pointer to the structure, or an element of an array of them."""
        named = node
        while isinstance(named, ArrayAccessNode):
            named = named.array
        name = _name(named)
        return (*self.pointers[name], node) if name in self.pointers else None

    def tail_access(self, node):
        """:meth:`buffer` of the structure whose tail ``node`` names, else ``None``."""
        if not isinstance(node, MemberAccessNode):
            return None
        found = (self.pointed if node.is_pointer else self.buffer)(node.object)
        return found if found is not None and found[0].member == node.member else None


def _is_zero(index):
    return isinstance(index, str) and _ZERO_RE.fullmatch(index.strip()) is not None


def _is_address(node):
    return isinstance(node, UnaryOpNode) and node.op == "&"


def _is_pointer(declaration):
    kind = str(getattr(declaration, "vtype", None) or "").strip()
    return kind.endswith("*") or kind == "auto"


class _Program:
    """The functions of a unit, and which structures they use as buffers of open length."""

    def __init__(self, converter, functions, tails):
        self.converter = converter
        self.functions = [_Function(f, converter, tails) for f in functions]
        self.tails = tails
        self.named = {}
        for function in self.functions:
            self.named.setdefault(str(function.function.name), []).append(function)
        for function in self.functions:
            for owner, container, key, node in function.uses:
                found = function.tail_access(node)
                if found is not None and self._opens(owner, container, key, function):
                    found[0].is_open = True

    def _opens(self, owner, container, key, function):
        """Whether a use of a tail at ``container[key]`` can reach past its first element."""
        if isinstance(owner, ArrayAccessNode) and key == "array":
            return not _is_zero(owner.index) or _is_address(
                function.owners.get(id(owner))
            )
        return self._decays(owner, container, key)

    def _decays(self, owner, container, key):
        """Whether an array at ``container[key]`` becomes a pointer to its first element."""
        if isinstance(owner, BinaryOpNode):
            return owner.op in ("+", "-")
        if isinstance(owner, UnaryOpNode):
            return owner.op == "*"
        if isinstance(owner, AssignmentNode):
            return key == "right" and _is_pointer(owner.left)
        if isinstance(owner, FunctionCallNode) and container is owner.args:
            parameters = self._parameters(owner, key)
            return bool(parameters) and all(_is_pointer(p) for p in parameters)
        return False

    def _parameters(self, call, position):
        """The parameter at ``position`` of each function that ``call`` can mean."""
        return [
            callee.function.params[position]
            for callee in self.named.get(str(_name(call.name)), [])
            if len(callee.function.params) > position
        ]

    def takes_buffer(self, call, position, tail=None):
        """Whether the function takes a reference to an open buffer there: some overload, or each without ``tail``."""
        taken = [
            found[0]
            for callee in self.named.get(str(_name(call.name)), [])
            if len(callee.function.params) > position
            for found in [
                callee.references.get(callee.function.params[position].name, (None,))
            ]
        ]
        if tail is not None:
            return tail in taken
        return bool(taken) and all(t is not None and t.is_open for t in taken)

    def is_only_tail(self, tail):
        """Whether each use of ``tail``'s buffers is an element of the array, or hands the buffer to a function."""
        if not tail.alone:
            return False
        for function in self.functions:
            if any(found[0] is tail for found in function.pointers.values()):
                return False
            names = {n for n, found in function.references.items() if found[0] is tail}
            if not names:
                continue
            for name in names:
                if function.references[name][1] not in function.function.params:
                    return False
            for owner, container, key, node in function.uses:
                if _name(node) not in names or key in _NAME_FIELDS:
                    continue
                if isinstance(owner, FunctionCallNode) and container is owner.args:
                    if self.takes_buffer(owner, key, tail):
                        continue
                    return False
                parent = function.owners.get(id(owner))
                if (
                    function.tail_access(owner) is None
                    or not isinstance(parent, ArrayAccessNode)
                    or parent.array is not owner
                ):
                    return False
        return True


def _address(node):
    if isinstance(node, UnaryOpNode) and node.op == "*":
        return node.operand
    return UnaryOpNode("&", node)


def _elements(found, whole):
    """A pointer to the first element of the tail of ``found``."""
    tail, declaration, pointer = found
    if tail in whole:
        return pointer
    qualifiers = list(declaration.qualifiers or [])
    first = pointer
    if tail.offset:
        first = CastNode("uchar*", pointer, qualifiers=list(qualifiers))
        first = BinaryOpNode(first, "+", str(tail.offset))
    return CastNode(f"{tail.element}*", first, qualifiers=qualifiers)


def _rewrite(program, function, whole):
    """Write the uses of a function's open buffers through pointers."""
    edits = []
    for owner, container, key, node in function.uses:
        if key in _NAME_FIELDS or isinstance(container, tuple):
            continue
        found = function.tail_access(node)
        if found is not None and found[0].is_open:
            if (isinstance(owner, ArrayAccessNode) and key == "array") or (
                program._decays(owner, container, key)
            ):
                edits.append((container, key, _elements(found, whole)))
                continue
        if isinstance(node, MemberAccessNode) and not node.is_pointer:
            name = _name(node.object)
            if name in function.references and function.references[name][0].is_open:
                node.is_pointer = True
            continue
        if _is_address(node) and _name(node.operand) in function.references:
            if function.references[_name(node.operand)][0].is_open:
                edits.append((container, key, node.operand))
            continue
        name = _name(node)
        if name in function.references:
            tail = function.references[name][0]
            if not tail.is_open or isinstance(owner, MemberAccessNode):
                continue
            if _is_address(owner):
                continue
            if isinstance(owner, FunctionCallNode) and container is owner.args:
                if program.takes_buffer(owner, key, tail):
                    continue
            edits.append((container, key, UnaryOpNode("*", node)))
        elif isinstance(owner, FunctionCallNode) and container is owner.args:
            if program.takes_buffer(owner, key):
                edits.append((container, key, _address(node)))
    for container, key, value in edits:
        _put(container, key, value)
    for tail, declaration in function.references.values():
        if not tail.is_open:
            continue
        kind = tail.element if tail in whole else str(declaration.vtype).rstrip("& ")
        declaration.vtype = f"{kind}*"
        assignment = function.initialized.get(id(declaration))
        if assignment is not None:
            assignment.right = _address(assignment.right)


def point_trailing_arrays(converter: Any, functions: list[Any]) -> int:
    """Read the open arrays at the end of buffers through pointers; returns how many structures have one."""
    tails = {}
    for name, struct in converter.struct_declarations.items():
        tail = _tail(converter, struct)
        if tail is not None:
            tails[name] = tail
    if not tails:
        return 0
    program = _Program(converter, functions, tails)
    opened = [tail for tail in tails.values() if tail.is_open]
    for tail in opened:
        tail.offset = _offset(converter, tail)
        if tail.offset is None:
            converter.refuse_import(
                f"'{tail.struct.name}::{tail.member}' is an array of open length at the end of a buffer, and the "
                "layout of the members in front of it is not known"
            )
    whole = {tail for tail in opened if program.is_only_tail(tail)}
    for function in program.functions:
        _rewrite(program, function, whole)
    return len(opened)
