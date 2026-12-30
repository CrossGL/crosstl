"""Structures renamed where an entry point has their name.

C++ keeps ``union rbits`` and ``kernel void rbits(...)`` apart, as MLX's ``random.metal`` declares them: a name in the
place of a type may still mean the structure ([basic.scope.hiding]). Slang, GLSL, Rust, C and the other targets have one
name for both, and inside such a CUDA kernel the plain name means the function. The host selects an entry point by its
name, so :func:`rename_entry_named_structs` gives the structure another one. Metal output writes ``union rbits``.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .scoped_walk import program_stages

__all__ = ["rename_entry_named_structs"]


def rename_entry_named_structs(program, target) -> dict:
    """Rename the structures of ``program`` that an entry point shares its name with; returns old -> new."""
    if target == "metal" or not isinstance(program, A.ShaderNode):
        return {}
    entries = {
        stage.entry_point.name
        for stage in program_stages(program)
        if getattr(stage, "entry_point", None) is not None
    }
    names = entries & {
        struct.name
        for owner in (program, *program_stages(program))
        for field in ("structs", "local_structs")
        for struct in getattr(owner, field, None) or []
    }
    if not names:
        return {}
    taken = {getattr(node, "name", None) for node in program.walk()}
    renamed = {}
    for name in sorted(names):
        renamed[name] = f"{name}_type"
        while renamed[name] in taken:
            renamed[name] += "_"
        taken.add(renamed[name])
    for node in list(program.walk()):
        if isinstance(node, (A.StructNode, A.NamedType)):
            if node.name in renamed:
                node.name = renamed[node.name]
        elif isinstance(node, A.FunctionCallNode) and call_name(node) in renamed:
            # No code calls an entry point, so this is a constructor.
            _rename_callee(node, renamed)
    return renamed


def _rename_callee(node, renamed):
    for field in ("function", "name"):
        callee = getattr(node, field, None)
        if isinstance(callee, A.IdentifierNode) and callee.name in renamed:
            callee.name = renamed[callee.name]
        elif isinstance(callee, str) and callee in renamed:
            setattr(node, field, renamed[callee])
