"""Structure members that refer to other device memory, read as pointers.

A member of a Metal argument buffer can be a reference (MSL 4.0 section 2.13)::

    struct Args { constant Uniforms& uniforms [[id(0)]]; device float& total [[id(1)]]; };
    kernel void k(constant Args& args [[buffer(0)]], ...) { args.total += args.uniforms.scale; }

The host encodes the address of another buffer there, as it does for ``constant Uniforms* uniforms``, and the shader
reads and writes the first element of that buffer. The targets without references printed the member as a value of the
structure, which put data where the host has an address and lost what the shader wrote.

:func:`point_reference_members` declares each such member as the pointer it is encoded as, and every use of it as the
pointer's element 0, and builds such a structure from the address of what its member refers to, so that every later pass and generator treats both spellings alike. Metal output keeps the
reference.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, element_type_node, iter_structs
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["point_reference_members"]

_KEEPING = frozenset({"metal", "cgl", "crossgl", ""})
_DEVICE_SPACES = frozenset({"device", "constant"})


def _space(member, reference):
    """The address space of the memory that ``member`` refers to, written with the type or before the member."""
    names = [str(reference.address_space or "")] + [
        str(getattr(attribute, "name", attribute))
        for attribute in getattr(member, "attributes", None) or []
    ]
    return next((name for name in names if name in _DEVICE_SPACES), None)


def _point(program):
    """Declare the members that refer to device memory as pointers.

    Returns ``[(name, type)]`` of them, and their positions in the structures that have any.
    """
    pointed, positions = [], {}
    for struct in iter_structs(program):
        for position, member in enumerate(getattr(struct, "members", None) or []):
            reference = getattr(member, "member_type", None)
            if not isinstance(reference, A.ReferenceType):
                continue
            space = _space(member, reference)
            if space is None:
                continue
            # A Metal reference is read-only through ``const``, an attribute of the member, or ``constant``.
            member.member_type = A.PointerType(
                reference.referenced_type, is_mutable=True, address_space=space
            )
            pointed.append((member.name, member.member_type))
            positions.setdefault(struct.name, set()).add(position)
    return pointed, positions


class _FirstElements(ScopedWalker):
    """Replaces each use of a member in ``pointed`` by element 0 of what it points to."""

    infers_locals = True

    def __init__(self, program, pointed, positions):
        super().__init__(program)
        self.positions = positions
        self.types = {id(declared) for _name, declared in pointed}
        others = {
            name
            for members in self.scope.structs.values()
            for name, declared in members.items()
            if id(declared) not in self.types
        }
        # The names that say which member is meant where the type of the object is not known.
        self.names = {name for name, _declared in pointed} - others

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if self._is_pointed(child):
                element = A.ArrayAccessNode(
                    child, A.LiteralNode(0, A.PrimitiveType("int"))
                )
                element.source_location = getattr(child, "source_location", None)
                set_child(node, field, key, element)
        if isinstance(node, A.FunctionCallNode):
            # A structure is built with what the member refers to, whose address the pointer holds.
            for position in self.positions.get(call_name(node), ()):
                if position < len(node.arguments or []):
                    referred = node.arguments[position]
                    if element_type_node(self.scope.node_type(referred)) is None:
                        address = A.UnaryOpNode("&", referred)
                        set_child(node, "arguments", position, address)

    def declare(self, node):
        self.visit(node)
        super().declare(node)

    def _is_pointed(self, node):
        if not isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
            return False
        declared = self.scope.node_type(node)
        if declared is None:
            return node.member in self.names
        return id(declared) in self.types


def point_reference_members(program, target) -> bool:
    """Read the references to device memory in structures as pointers; returns whether there were any."""
    if str(target or "").lower() in _KEEPING or not isinstance(program, A.ShaderNode):
        return False
    pointed, positions = _point(program)
    if pointed:
        _FirstElements(program, pointed, positions).run_program()
    return bool(pointed)
