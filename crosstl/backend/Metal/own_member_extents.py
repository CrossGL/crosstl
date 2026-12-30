"""Members whose type or length names a constant of their own structure.

``struct Tile { static constexpr constant int N = 6; float d[N]; metal::array<float, N * 2> e; };`` declares ``N`` inside
of the structure, and CrossGL structures have no static members, so the members printed a name that nothing declares.
:func:`resolve_own_extents` puts the numbers there.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .MetalAst import StructNode, VariableNode

__all__ = ["resolve_own_extents"]

_NAME = re.compile(r"(?<![\w.:])(?:::)?[A-Za-z_]\w*(?!\s*::)\b")


def resolve_own_extents(codegen: Any, structs: Sequence[Any]) -> None:
    """Write the constants of each structure of ``structs`` into the types and lengths of its members."""
    constants: dict = {}
    for owner, name in codegen.struct_static_constant_members:
        constants.setdefault(owner, set()).add(name)
    for struct in structs:
        if not isinstance(struct, StructNode) or not getattr(struct, "name", None):
            continue
        owner = codegen.map_struct_name(struct.name)
        own = _visible_constants(codegen, struct, constants)
        if not own or getattr(struct, "template_parameters", None):
            continue
        previous = codegen.current_struct_static_constant_owner
        codegen.current_struct_static_constant_owner = owner
        try:
            for member in struct.members or []:
                if isinstance(member, VariableNode) and own.get(member.name) != owner:
                    _resolve_member(codegen, struct, member, own)
        finally:
            codegen.current_struct_static_constant_owner = previous


def _visible_constants(codegen, struct, constants):
    """Name -> owner of the constants that ``struct`` and the structures around it declare."""
    visible, scope = {}, str(struct.name)
    while scope:
        owner = codegen.map_struct_name(scope)
        for name in constants.get(owner, ()):
            visible.setdefault(name, owner)
        scope = scope.rpartition("::")[0]
    return visible


def _resolve_member(codegen, struct, member, own):
    def value(match):
        if match[0] not in own:
            return match[0]
        return codegen.render_resolved_static_constant((own[match[0]], match[0]))

    def number(text):
        evaluated = codegen.evaluate_concrete_array_extent(text)
        return text if evaluated is None else str(evaluated)

    changed = False
    extents = list(getattr(member, "array_sizes", None) or [])
    for i, extent in enumerate(extents):
        if extent is None:
            continue
        text = (
            extent if isinstance(extent, str) else codegen.format_array_extent(extent)
        )
        resolved = number(_NAME.sub(value, text))
        if resolved != text or not isinstance(extent, str):
            extents[i], changed = resolved, True
    declared = str(member.vtype or "")
    if "<" in declared:
        head, _, arguments = declared.partition("<")
        resolved = head + "<" + _NAME.sub(value, arguments)
        if resolved != declared:
            member.vtype, changed = resolved, True
    if not changed:
        return
    member.array_sizes = extents
    types = codegen.struct_member_types.get(struct.name)
    if types is not None:
        types[member.name] = codegen.resolve_struct_member_declaration_type(
            struct, member
        )
