"""Static members of structures, which hold no part of a value.

``struct Limits { static constant uint max = 7; uint used[max]; };`` declares a constant, and the importers have written
its value where the source reads ``Limits::max``. Most generators took it for a field: every value of the structure got
one more member, which moves the others in a buffer (CUDA, Mojo, HLSL), or the structure was refused (SPIR-V, OpenCL
C). :func:`drop_static_members` writes the value where the size of an array names the constant and removes the member.
One that the program still reads by name stays. Metal and CrossGL declare such members themselves.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.array_utils import evaluate_literal_int_expression
from ..codegen.spirv_union_storage import is_static_member
from .hub_types import iter_structs

__all__ = ["drop_static_members"]

# The languages whose generators write a static member as one.
_KEPT_BY = frozenset({"", "metal", "cgl", "crossgl"})
# The languages whose generators would write one in a structure that holds nothing else.
_DROPPED_ALONE = frozenset({"wgsl", "webgpu", "slang"})


def _is_constant(member):
    return not isinstance(member, A.FunctionNode) and is_static_member(member)


def _write_sizes(struct):
    """Write the value of ``struct``'s constants in the sizes of its arrays; the names that the sizes still read."""
    values = {}
    for member in filter(_is_constant, struct.members):
        value = evaluate_literal_int_expression(
            getattr(member, "default_value", None), values
        )
        if value is not None:
            values[member.name] = value
    unwritten = set()
    for member in struct.members:
        node = getattr(member, "member_type", None)
        while isinstance(node, A.ArrayType):
            named = _names(node.size)
            if named & values.keys():
                size = evaluate_literal_int_expression(node.size, values)
                if size is not None:
                    node.size = A.LiteralNode(size, A.PrimitiveType("int"))
                    named = set()
            unwritten |= named
            node = node.element_type
    return unwritten


def _names(size):
    if not isinstance(size, A.ASTNode):
        return set()
    return {node.name for node in size.walk() if isinstance(node, A.IdentifierNode)}


def drop_static_members(program, target) -> None:
    """Remove the static members of ``program``'s structures that nothing reads."""
    target = str(target or "").lower()
    if target in _KEPT_BY:
        return
    holders = [
        struct
        for struct in iter_structs(program)
        if isinstance(struct, A.StructNode) and any(map(_is_constant, struct.members))
    ]
    if not holders:
        return
    read = {
        node.member for node in program.walk() if isinstance(node, A.MemberAccessNode)
    }
    for struct in holders:
        needed = read | _write_sizes(struct)
        members = [
            member
            for member in struct.members
            if member.name in needed or not _is_constant(member)
        ]
        if members or target in _DROPPED_ALONE:
            struct.members = members
