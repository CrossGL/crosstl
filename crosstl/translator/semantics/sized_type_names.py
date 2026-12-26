"""Types whose names spell the size every such type has: ``float32_t``, ``i32vec2``, ``f64mat3``.

GLSL's ``GL_EXT_shader_explicit_arithmetic_types`` and HLSL (Shader Model 6.2) name them beside ``float``, ``ivec2`` and
``dmat3``, which are the same types. The generators only know the second names, so a program gets those. Types of 8, 16
and 64 bits that have no other name keep theirs. WGSL output also needs ``half`` for ``float16_t``: its buffers of
half precision values are widened by that name.
"""

from __future__ import annotations

import re

from .. import ast as A
from .hub_types import iter_functions, iter_structs

__all__ = ["respell_sized_types"]

_SCALARS = {
    "float32_t": "float",
    "float64_t": "double",
    "int32_t": "int",
    "uint32_t": "uint",
}
_PREFIXES = {"f32": "", "f64": "d", "i32": "i", "u32": "u"}
_NAME = re.compile(
    r"\b(?:(?:float|u?int)(?:32|64)_t|[fiu]32vec[234]|f64vec[234]|f(?:32|64)mat[234](?:x[234])?)\b"
)
_HALF = re.compile(r"\bfloat16_t\b")


def _respelled(match):
    name = match.group(0)
    if name in _SCALARS:
        return _SCALARS[name]
    prefix = _PREFIXES.get(name[:3])
    return name if prefix is None else prefix + name[3:]


def respell_sized_types(program, target) -> int:
    """Give the sized types of ``program`` their usual names; returns how many names changed."""
    declared = {struct.name for struct in iter_structs(program)}
    declared |= {function.name for function in iter_functions(program)}
    changed, seen, pending = 0, set(), [program]
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(node)
            continue
        if isinstance(node, dict):
            pending.extend(node.values())
            continue
        if not isinstance(node, A.ASTNode) or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, (A.TypeNode, A.IdentifierNode)):
            name = getattr(node, "name", None)
            if isinstance(name, str) and name not in declared:
                new = _NAME.sub(_respelled, name)
                if target == "wgsl":
                    new = _HALF.sub("half", new)
                if new != name:
                    node.name = new
                    if getattr(node, "identifier", None) == name:
                        node.identifier = new
                    changed += 1
        for field, value in vars(node).items():
            if field not in ("parent", "source_location"):
                pending.append(value)
    return changed
