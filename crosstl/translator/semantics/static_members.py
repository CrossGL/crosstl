"""Static members of structures, which hold no part of a value.

``struct Limits { static constant uint max = 7; };`` declares a constant, and the importers have written its value where
the source reads ``Limits::max``. The WGSL and Slang generators took it for a field: every value of the structure got
one more member, which moves the others in a buffer, and Slang output spelled it ``uint max : static``, which slangc
rejects. :func:`drop_static_members` removes such members. One that the program still reads by name stays.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.spirv_union_storage import is_static_member
from .hub_types import iter_structs

__all__ = ["drop_static_members"]

_TARGETS = frozenset({"wgsl", "webgpu", "slang"})


def drop_static_members(program, target) -> None:
    """Remove the static members of ``program``'s structures that nothing reads."""
    if str(target or "").lower() not in _TARGETS:
        return
    holders = [
        struct
        for struct in iter_structs(program)
        if isinstance(struct, A.StructNode)
        and any(map(is_static_member, struct.members))
    ]
    if not holders:
        return
    read = {
        node.member for node in program.walk() if isinstance(node, A.MemberAccessNode)
    }
    for struct in holders:
        struct.members = [
            member
            for member in struct.members
            if member.name in read or not is_static_member(member)
        ]
