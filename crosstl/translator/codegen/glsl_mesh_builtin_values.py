"""Values a GLSL mesh stage writes to the ``int`` per-primitive built-ins.

GL_EXT_mesh_shader declares ``gl_PrimitiveID``, ``gl_Layer`` and ``gl_ViewportIndex`` of ``gl_MeshPerPrimitiveEXT``
as ``int``, and GLSL converts no ``uint`` to ``int`` implicitly (GLSL 4.60 section 4.1.10). HLSL
(``SV_PrimitiveID``, ``SV_RenderTargetArrayIndex``, ``SV_ViewportArrayIndex``) and MSL (``[[primitive_id]]``,
``[[render_target_array_index]]``, ``[[viewport_array_index]]``) declare these members ``uint``, so a value of the
member's type is written through ``int(...)``. The conversion keeps the bits, which is the value the source writes
for every index the pipeline can use.
"""

from __future__ import annotations

import re

__all__ = ["glsl_mesh_builtin_value", "glsl_mesh_distance_statement"]

_INT_PRIMITIVE_BUILTIN = re.compile(
    r"^gl_MeshPrimitivesEXT\[.*\]\.(?:gl_PrimitiveID|gl_Layer|gl_ViewportIndex)$",
    re.S,
)
_INT_LITERAL = re.compile(r"^-?\d+$")

_FLOAT_ARRAY = re.compile(r"float\s*\[(\d+)\]")
_FLOAT_VECTOR = re.compile(r"vec([234])")


def glsl_mesh_builtin_value(codegen, target: str, value: str, value_type) -> str:
    """``value`` as the ``int`` the built-in ``target`` holds, when ``value_type`` is another type."""
    if not _INT_PRIMITIVE_BUILTIN.match(target) or _INT_LITERAL.match(value):
        return value
    mapped = codegen.map_type(value_type) if value_type is not None else None
    if mapped == "int":
        return value
    return f"int({value})"


def glsl_mesh_distance_statement(codegen, target, value, value_type, indent):
    """The assignment of an array or a vector to the distances ``target``, an array that takes no whole value; else
    ``None``."""
    if not target.endswith((".gl_ClipDistance", ".gl_CullDistance")):
        return None
    text = codegen.type_name_string(value_type) or ""
    array = _FLOAT_ARRAY.fullmatch(text)
    vector = _FLOAT_VECTOR.fullmatch(codegen.map_type(value_type) or "")
    if array is None and vector is None:
        return None
    count = int((array or vector).group(1))
    declared = f"float cgl_distances[{count}]" if array else f"vec{count} cgl_distances"
    lines = [f"{{ {declared} = {value};"]
    lines += [f"{target}[{i}] = cgl_distances[{i}];" for i in range(count)]
    return f"{indent}{' '.join(lines)} }}\n"
