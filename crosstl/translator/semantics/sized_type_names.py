"""Types whose names spell the size every such type has: ``float32_t``, ``i32vec2``, ``f64mat3``, ``uint16_t3``.

GLSL's ``GL_EXT_shader_explicit_arithmetic_types`` and HLSL (Shader Model 6.2) name them beside ``float``, ``ivec2`` and
``dmat3``, which are the same types. The generators only know the second names, so a program gets those. Vectors of 8,
16 and 64 bits get GLSL's names, ``u16vec3`` for ``uint16_t3``, ``ushort3`` and ``vector<uint16_t, 3>``. The scalars of
those sizes keep their names, apart from C's ``long``, which not every target has. WGSL output also needs ``half`` for
``float16_t``: its buffers of half precision values are widened by that name.

``half2x2`` and ``double2x2`` are square, so their shape is known. ``float32_t2x3`` becomes ``float2x3``, which
:mod:`.matrix_spellings` refuses.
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
    "long": "int64_t",
    "ulong": "uint64_t",
}
_PREFIXES = {"f32": "", "f64": "d", "i32": "i", "u32": "u"}
# Vectors and matrices named after a scalar, ``float32_t3`` and ``half2x2``.
_VECTORS = {
    "float16_t": "f16vec",
    "float32_t": "vec",
    "float64_t": "dvec",
    "int8_t": "i8vec",
    "int16_t": "i16vec",
    "int32_t": "ivec",
    "int64_t": "i64vec",
    "uint8_t": "u8vec",
    "uint16_t": "u16vec",
    "uint32_t": "uvec",
    "uint64_t": "u64vec",
    "char": "i8vec",
    "uchar": "u8vec",
    "short": "i16vec",
    "ushort": "u16vec",
    "long": "i64vec",
    "ulong": "u64vec",
}
# The names that only ``vector<float, 3>`` still needs: ``float3`` is a name the generators know.
_TEMPLATE_VECTORS = {
    **_VECTORS,
    "float": "vec",
    "half": "f16vec",
    "double": "dvec",
    "int": "ivec",
    "uint": "uvec",
    "bool": "bvec",
}
_MATRICES = {
    "float": "mat",
    "half": "f16mat",
    "float16_t": "f16mat",
    "float32_t": "mat",
    "double": "dmat",
    "float64_t": "dmat",
}
_ELEMENTS = {**_SCALARS, "half": "half", "float16_t": "half", "double": "double"}
_SIZED = r"(?:float(?:16|32|64)|u?int(?:8|16|32|64))_t"
_NAME = re.compile(
    rf"\b(?:(?P<vector>{_SIZED}|u?(?:char|short|long))(?P<lanes>[234])"
    r"|(?P<matrix>float(?:16|32|64)_t|u?int32_t|half|double)(?P<first>[234])x(?P<second>[234])"
    r"|(?:float|u?int)(?:32|64)_t|u?long"
    r"|[fiu]32vec[234]|f64vec[234]|f(?:32|64)mat[234](?:x[234])?)\b"
)
_TEMPLATE = re.compile(
    r"\b(?P<shape>vector|matrix)<\s*(?P<element>\w+)\s*,\s*(?P<first>[234])\s*(?:,\s*(?P<second>[234])\s*)?>"
)
_HALF = re.compile(r"\bfloat16_t\b")


def _respelled(match):
    name = match.group(0)
    if match["vector"]:
        return _VECTORS[match["vector"]] + match["lanes"]
    if match["matrix"]:
        element, first, second = match["matrix"], match["first"], match["second"]
        if first == second and element in _MATRICES:
            return _MATRICES[element] + first
        return f"{_ELEMENTS[element]}{first}x{second}"
    if name in _SCALARS:
        return _SCALARS[name]
    prefix = _PREFIXES.get(name[:3])
    return name if prefix is None else prefix + name[3:]


def _untemplated(match):
    """``vec3`` for ``vector<float, 3>`` and ``mat3`` for ``matrix<float, 3, 3>``."""
    element, first, second = match["element"], match["first"], match["second"]
    if match["shape"] == "vector" and second is None:
        prefix = _TEMPLATE_VECTORS.get(element)
    else:
        prefix = _MATRICES.get(element) if first == second else None
    return match.group(0) if prefix is None else prefix + first


def _template_text(node):
    """``vector<float, 3>`` as text for a type with these arguments, else ``None``."""
    if getattr(node, "name", None) not in ("vector", "matrix"):
        return None
    arguments = [
        str(getattr(argument, "name", None) or getattr(argument, "value", ""))
        for argument in getattr(node, "generic_args", None) or []
    ]
    return f"{node.name}<{', '.join(arguments)}>" if arguments else None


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
                template = _template_text(node)
                new = _TEMPLATE.sub(_untemplated, template or name)
                if template and new == template:
                    new = name
                elif template:
                    node.generic_args = []
                new = _NAME.sub(_respelled, new)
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
