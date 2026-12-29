"""Prove widths in Metal vector declarations before matching a member call.

In a tile reduction, a method may take a reference to a vector whose width is a
static constant of the tile. Its caller can use a *different* tile type's
constant to size a local. Resolve each name where it was declared. Emitting a
free function loses the scope of the method, and waiting for the parser to
resolve the local is too late for template deduction.
"""

import re

from .static_member_constants import static_member_constant_substituter

_VECTOR = re.compile(
    r"(?<![\w:])(?:::)?metal::vec\s*<\s*[A-Za-z_]\w*\s*,\s*(?P<width>[A-Za-z_]\w*)\s*>"
)


def vector_width_edits(preprocessor, code, structs, type_aliases, excluded_spans):
    """Edits to the width token alone, leaving unproven and non-native widths intact."""
    if "metal::vec" not in code or not _VECTOR.search(code):
        return []
    if not any(struct.methods or struct.template_methods for struct in structs):
        return []
    masked = preprocessor._mask_comments_and_literals(code)
    substitute = static_member_constant_substituter(preprocessor, structs)
    edits = []
    for struct in structs:
        owner = struct.qualified_name or struct.name
        for method in (*struct.methods, *struct.template_methods):
            if "vec" not in method.parameters:
                continue
            start, end = method.span
            # Restrict the lookup to this parameter list. A local of the same
            # name in the method body can have a different value.
            offset = code.find(method.parameters, start, end - len(method.body))
            if offset < 0:
                continue
            for vector in _VECTOR.finditer(
                masked, offset, offset + len(method.parameters)
            ):
                name = vector["width"]
                if name in method.template_parameters or name in method.parameter_names:
                    continue
                value = substitute(f"{owner}::{name}", {})
                if value in ("2", "3", "4"):
                    edits.append((*vector.span("width"), value))

    bodies = [
        function.body_span
        for function in preprocessor._find_non_template_function_definitions(
            code, list(excluded_spans)
        )
        if _VECTOR.search(masked, *function.body_span)
    ]
    if not bodies:
        return edits
    bindings = preprocessor._collect_local_integral_constant_bindings(
        code, bodies, type_aliases, static_member_constants=substitute
    )
    for start, end in bodies:
        for vector in _VECTOR.finditer(masked, start, end):
            name = vector["width"]
            visible = preprocessor._local_integral_constants_at(
                bindings, vector.start(), names={name}
            )
            value = visible.get(name)
            if value in ("2", "3", "4"):
                edits.append((*vector.span("width"), value))
    return edits
