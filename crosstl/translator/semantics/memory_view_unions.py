"""Removal of the unions whose members a lowered program reads from the words of their memory.

A pointer to a structure with a union, such as llama.cpp's ``block_q4_1``, becomes a byte index, and each member of
the union is read from its own bytes (:mod:`.memory_views`). The union is then the type of nothing, and the generators
would refuse to declare the ones they have no storage for.
"""

from __future__ import annotations

from .. import ast as A
from .declared_types import _type_references
from .hub_types import iter_structs

__all__ = ["drop_unused_unions"]


def _is_union(struct):
    return any(
        str(getattr(attribute, "name", "")).lower() == "union_layout"
        for attribute in getattr(struct, "attributes", None) or []
    )


def _unused_unions(program):
    """The ids of the unions, and of the structures that hold one, which nothing else in ``program`` names."""
    structs = {
        struct.name: struct
        for struct in iter_structs(program)
        if isinstance(struct, A.StructNode)
    }
    held = {name: _type_references(struct, ()) for name, struct in structs.items()}
    found = {name for name, struct in structs.items() if _is_union(struct)}
    grown = True
    while grown and found:
        holders = {name for name in structs if name not in found and held[name] & found}
        found |= holders
        grown = bool(holders)
    if not found:
        return set()
    hidden = {id(structs[name]) for name in found}
    pending = _type_references(program, hidden) & found
    while pending:
        name = pending.pop()
        found.discard(name)
        pending |= held[name] & found
    return {id(structs[name]) for name in found}


def drop_unused_unions(program) -> None:
    """Remove from ``program`` the unions, and the structures that hold one, which nothing names any more."""
    unused = _unused_unions(program)
    if not unused:
        return
    owners = [program, *(getattr(program, "stages", None) or {}).values()]
    for owner in owners:
        for field in ("structs", "local_structs"):
            structs = getattr(owner, field, None)
            if isinstance(structs, list):
                structs[:] = [struct for struct in structs if id(struct) not in unused]
