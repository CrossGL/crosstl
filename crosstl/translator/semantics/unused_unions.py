"""Unions that no kernel uses, left out of the program.

A header declares unions for all its users, and llama.cpp's has one for each kind of quantized block. Every target but
Metal, CUDA and HIP keeps a union as words, and refuses one whose members have no such form or whose alignment changes
the structure around it. That is no reason to refuse a kernel that does not name the union.
"""

from __future__ import annotations

from .. import ast as A
from .declared_types import _type_references
from .hub_types import iter_functions

__all__ = ["drop_unused_unions"]

_KEEP = frozenset({"cgl", "crossgl", "cuda", "hip", "metal", "msl"})


def drop_unused_unions(program, target) -> None:
    """Remove the unions of ``program``, and the structures that hold one, that nothing else names."""
    if str(target or "").lower() in _KEEP or not isinstance(program, A.ShaderNode):
        return
    structs = [node for node in program.structs or [] if isinstance(node.name, str)]
    holders = _holders(structs)
    if not holders or not any(True for _function in iter_functions(program)):
        return
    hidden = {id(node) for node in holders.values()}
    pending, used = sorted(_type_references(program, hidden)), set()
    while pending:
        node = holders.get(pending.pop())
        if node is not None and id(node) not in used:
            used.add(id(node))
            pending.extend(sorted(_type_references(node, hidden - {id(node)})))
    unused = hidden - used
    if unused:
        program.structs = [node for node in program.structs if id(node) not in unused]


def _holders(structs):
    """``{name: structure}`` of the unions, and of the structures that have one as a member or in one."""
    found = {
        node.name: node
        for node in structs
        if any(
            str(attribute.name).lower() == "union_layout"
            for attribute in node.attributes or []
        )
    }
    if not found:
        return found
    named = {
        node.name: _type_references(node, frozenset())
        for node in structs
        if node.name not in found
    }
    while True:
        more = {
            node.name: node
            for node in structs
            if node.name not in found and not named[node.name].isdisjoint(found)
        }
        if not more:
            return found
        found.update(more)
