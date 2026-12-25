"""Prototypes of function templates that are defined elsewhere in the source.

::

    template <typename T> float erfc(T x);                       // one header declares it for its own use
    template <typename U> float erfc(U value) { ... }            // another defines it

Both declare one template ([temp.over.link]/6: the names of template and function parameters do not matter), so the
prototype is no overload that competes with the definition.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["declares_template"]

_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")


def _shape(preprocessor: Any, header: str, name: str) -> tuple[str, ...] | None:
    """The template head, result and parameter types of ``header``, with its own parameter names numbered."""

    angle = header.find("<")
    angle_end = preprocessor._find_matching_template_param_angle(header, angle)
    if angle < 0 or angle_end is None:
        return None
    head = header[angle + 1 : angle_end]
    declarator = re.search(rf"\b{re.escape(name)}\s*\(", header[angle_end + 1 :])
    if declarator is None:
        return None
    opening = angle_end + declarator.end()
    closing = preprocessor._find_matching_delimiter(header, opening, "(", ")")
    if closing is None:
        return None
    result = header[angle_end + 1 : angle_end + 1 + declarator.start()]
    numbers = {
        parameter: f"${index}"
        for index, parameter in enumerate(preprocessor._template_parameter_names(head))
    }

    def normalized(text: str) -> str:
        text = _IDENTIFIER_RE.sub(
            lambda match: (
                numbers[match.group()] if match.group() in numbers else match.group()
            ),
            text,
        )
        return re.sub(r"\s+", "", re.sub(r"\b(?:inline|static|const)\b", "", text))

    parameters = [
        # The name of a parameter ends its declaration; `T` alone names a type.
        (
            re.sub(r"(?<=[\s*&>])(?!\$)[A-Za-z_]\w*\s*$", "", part.strip())
            if re.search(r"[\s*&>]", part.strip())
            and not re.fullmatch(r"const\s+[A-Za-z_]\w*", part.strip())
            else part
        )
        for part in preprocessor._split_top_level_commas(header[opening + 1 : closing])
    ]
    defaults = [
        preprocessor._split_top_level_assignment(part)[0]
        for part in preprocessor._split_top_level_commas(head)
    ]
    return (
        ",".join(normalized(part) for part in defaults),
        normalized(result),
        ",".join(normalized(part) for part in parameters),
    )


def declares_template(preprocessor: Any, code: str, call: Any, template: Any) -> bool:
    """Whether the declaration ``call`` in ``code`` is a prototype of the function template ``template``."""

    after = code[call.span[1] :].lstrip()
    if not after.startswith(";"):
        return False
    # Comments between the declarations are no part of them.
    code = preprocessor._mask_comments_and_literals(code)
    start = preprocessor._function_declaration_start(code, call.span[0])
    # The declaration may be the first of its namespace.
    head = re.search(r"\btemplate\s*<", code[start : call.span[0]])
    if head is None:
        return False
    header = code[start + head.start() : call.span[1]]
    definition = code[template.span[0] : template.body_start]
    shape = _shape(preprocessor, header, template.name)
    return shape is not None and shape == _shape(
        preprocessor, definition, template.name
    )
