"""Structures with a base structure, ``struct Lamp : Light { float range; };``.

The Metal Shading Language has no derived classes (specification, section 1.5.4), but Apple's compiler reads them, and
type traits derive from ``metal::true_type`` or from one another. Such a base holds no data. One with members of its
own would leave them out of the CrossGL structure: ``lights[1].range`` was then read at the wrong bytes.
:func:`refuse_inherited_members` refuses a program that uses such a structure.
"""

from __future__ import annotations

import re

from .MetalAst import VariableNode

__all__ = ["refuse_inherited_members"]

_ACCESS = re.compile(r"\b(?:public|private|protected|virtual)\b")
# A name in front of ``::`` is a scope, and needs no value of the structure.
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*\b(?!\s*::)")


def refuse_inherited_members(codegen, ast) -> None:
    """Refuse each structure of ``codegen`` that inherits data and that a function or another structure names."""
    structs = codegen.struct_declarations
    derived = {
        name: base
        for name, struct in structs.items()
        if (base := _base_with_data(struct, structs)) is not None
    }
    if not derived:
        return
    used = set()
    for name, struct in structs.items():
        used |= _names(codegen, struct.members) - {name}
    for field, value in vars(ast).items():
        if field not in {"struct", "structs"}:
            used |= _names(codegen, value)
    for name in sorted(derived.keys() & used):
        codegen.refuse_import(
            f"structure '{name}' inherits the members of '{derived[name]}'; Metal has no derived classes, and CrossGL "
            f"structures have no bases: declare a member of type '{derived[name]}' instead"
        )


def _base_with_data(struct, structs, seen=frozenset()):
    """The first base of ``struct`` that has data members, its own or inherited ones."""
    for base in getattr(struct, "base_types", None) or ():
        words = _ACCESS.sub(" ", str(base)).strip().lstrip(":")
        name = words if words in structs else words.split("<")[0].strip()
        declared = structs.get(name) or structs.get(name.rpartition("::")[2])
        if declared is None or name in seen:
            continue
        if any(
            isinstance(member, VariableNode)
            and "static" not in {str(q).lower() for q in member.qualifiers or []}
            for member in declared.members or []
        ):
            return name
        inherited = _base_with_data(declared, structs, seen | {name})
        if inherited is not None:
            return inherited
    return None


def _names(codegen, root):
    """The identifiers in the types and names below ``root``."""
    names, pending, seen = set(), [root], set()
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            names.update(_IDENTIFIER.findall(node))
        elif id(node) not in seen:
            seen.add(id(node))
            pending.extend(codegen.iter_ast_children(node))
    return names
