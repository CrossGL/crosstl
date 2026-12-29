"""Function templates that take the mesh object of a ``[[mesh]]`` function.

::

    template <typename Mesh>
    void corner(thread Mesh& mesh, uint i) { mesh.set_index(i, i); }

CrossGL has arrays in place of the mesh object, so no generic function can take one. The constrained call pass therefore
instantiates such a template at the type of each call's mesh object, as it does for the templates of
:mod:`.atomic_handle_parameters`.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = ["add_mesh_object_types", "mesh_object_template_names"]

_MESH_USE = re.compile(
    r"\.\s*set_(?:vertex|primitive|index|indices|primitive_count)\s*\("
)


def mesh_object_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` that call a method of ``metal::mesh``."""
    if not templates or "set_primitive_count" not in code:
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    return {
        template.name
        for template in templates
        if _MESH_USE.search(masked, *template.span)
    }


_MESH_TYPE = re.compile(r"(?:(?:::)?metal\s*::\s*)?mesh\s*<")
# `Mesh copy = out;`, `thread Mesh& same = out;`, `Mesh copy = Mesh(out);` and `auto copy{out};`.
_COPY = re.compile(
    r"(?<![\w.])[A-Za-z_][\w:]*(?:\s*<[^;{}()=]*>)?(?:\s*&\s*|\s+)(?P<name>[A-Za-z_]\w*)\s*"
    r"(?:=\s*(?:\w*\s*[({])?|[({])\s*(?P<mesh>[A-Za-z_]\w*)\s*[)}]?\s*;"
)


def add_mesh_object_types(
    preprocessor: Any,
    code: str,
    skipped_spans: Sequence[Any],
    type_aliases: Any,
    variable_types: dict,
) -> None:
    """Record the type of each mesh object, a parameter or a local copy of one, in ``variable_types``."""
    if "set_primitive_count" not in code:
        return
    found = False
    for function in preprocessor._find_non_template_function_definitions(
        code, skipped_spans
    ):
        start, end = function.body_span
        header = code[function.span[0] : start - 1]
        span = preprocessor._function_parameter_list_span(header)
        if span is None:
            continue
        meshes = {}
        for parameter in preprocessor._split_top_level_commas(
            header[span[0] + 1 : span[1]]
        ):
            declared = preprocessor._strip_metal_attributes(parameter)
            name = preprocessor._declared_data_member_name(declared)
            kind = re.sub(r"\b(?:thread|const)\b|&", " ", declared).strip()
            if not name or not kind.endswith(name):
                continue
            kind = preprocessor._resolve_type_aliases_at(
                kind[: -len(name)].strip(), type_aliases, function.span[0]
            )
            if _MESH_TYPE.match(kind):
                meshes[name] = kind
                variable_types.setdefault(name, []).append((start, kind))
        if not meshes:
            continue
        found = True
        for match in _COPY.finditer(code, start, end):
            kind = meshes.get(match.group("mesh"))
            if kind is not None:
                name = match.group("name")
                meshes[name] = kind
                entries = variable_types.setdefault(name, [])
                entries[:] = [item for item in entries if item[0] != match.start()]
                entries.append((match.start(), kind))
    if found:
        for entries in variable_types.values():
            entries.sort(key=lambda item: item[0])
