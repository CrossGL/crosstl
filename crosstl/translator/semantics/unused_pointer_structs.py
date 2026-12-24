"""Structures with pointer members that a program declares and never uses.

A Metal shader often includes a header that declares every argument buffer of the application, while its own entry
points take only some of them. An argument buffer that an entry point takes is flattened into separate resources
(:mod:`.metal_argument_buffers`), but the structures left over still held pointers. HLSL, GLSL and SPIR-V have no
pointer members: HLSL and SPIR-V output refused the program for a declaration without effect, and GLSL output kept
the pointer, which no compiler accepts. :func:`drop_unused_pointer_structs` removes such a structure when nothing
that remains names it.
"""

from __future__ import annotations

import re

from .. import ast as A
from .declared_types import _nodes

__all__ = ["drop_unused_pointer_structs"]

_WORD = re.compile(r"[A-Za-z_]\w*")


def _words(program, skip):
    """Every identifier that a node outside ``skip`` spells: declared names, references and type names."""
    words = set()
    for node in _nodes(program, skip):
        for value in vars(node).values():
            if isinstance(value, str):
                words.update(_WORD.findall(value))
    return words


def _holds_pointer(struct):
    # An enumeration that carries data has variants among its members, which have no type.
    return any(
        isinstance(node, A.PointerType)
        for member in struct.members or []
        if hasattr(member, "member_type")
        for node in _nodes(member.member_type)
    )


def drop_unused_pointer_structs(program) -> int:
    """Remove ``program``'s structures that hold a pointer and that nothing else names; returns how many."""
    structs = list(getattr(program, "structs", None) or [])
    dropped = {
        id(struct)
        for struct in structs
        if isinstance(struct, A.StructNode) and _holds_pointer(struct)
    }
    while dropped:
        # A structure that something kept names is kept, and so are the structures that it names in turn.
        words = _words(program, dropped)
        used = {
            id(struct)
            for struct in structs
            if id(struct) in dropped and struct.name in words
        }
        if not used:
            break
        dropped -= used
    if dropped:
        program.structs = [struct for struct in structs if id(struct) not in dropped]
    return len(dropped)
