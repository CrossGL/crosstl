"""Objects of library integral constants as operands.

``metal::integral_constant<int, 4>`` converts to its value, so a stride may be a type::

    template <typename Step> void load(const device float* from, Step step) { ... from[i * step + j] ... }

    load(from, metal::integral_constant<int, 4>{});

The structure that ``integral_constant_tags.py`` writes for the type has no conversion. ``tag_operands_as_values``
replaces the parameter or local by its value where an operator, a condition or a subscript takes it, and where it is
called (``step()``). An object that a function takes as a whole argument stays: that parameter may have the type.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from .name_patterns import any_name

__all__ = ["tag_operands_as_values"]

_OPERATORS = frozenset("+-*/%<>!&|^?~")
_CONDITION_RE = re.compile(r"\b(?:if|while)\s*(?:constexpr\s*)?\(\s*\Z")
_CALL_RE = re.compile(r"\s*\(\s*\)")


def tag_operands_as_values(
    preprocessor: Any, code: str, values: Mapping[str, str]
) -> str:
    """``code`` with operands of the tag structures in ``values`` written as the value of their type."""

    declared = re.compile(
        rf"(?<![\w:])(?P<type>{any_name(sorted(values))})\s*&?\s*(?P<name>[A-Za-z_]\w*)\s*(?=[,)=;{{])"
    )
    masked = preprocessor._mask_comments_and_literals(code)
    if declared.search(masked) is None:
        return code
    spans = preprocessor._find_template_declaration_spans(code)
    replacements = []
    for function in preprocessor._find_non_template_function_definitions(code, spans):
        start, end = function.body_span
        found: dict[str, list[tuple[str, int]]] = {}
        for match in declared.finditer(masked, function.span[0], end):
            found.setdefault(match["name"], []).append(
                (values[match["type"]], match.end())
            )
        if not found:
            continue
        names = preprocessor._local_variable_names(masked[start:end])
        for name, declarations in found.items():
            parameter = declarations[0][1] <= start
            if len(declarations) != 1 or (parameter and name in names):
                # Another declaration of the name may hide this one.
                continue
            value, behind = declarations[0]
            # Search only the visible part of this function. Offsets and
            # lookbehinds still refer to the original masked source.
            uses = re.compile(rf"(?<![\w.])(?<!->)(?<!::){name}\b")
            for use in uses.finditer(masked, max(behind, start), end):
                after = _operand_end(masked, use.start(), use.end())
                if after is not None:
                    replacements.append((use.start(), after, value))
    return preprocessor._apply_text_replacements(code, sorted(replacements))


def _operand_end(masked: str, start: int, end: int) -> int | None:
    """Where the operand that starts at ``start`` ends, or ``None`` where the object itself is used."""

    call = _CALL_RE.match(masked, end)
    if call is not None:
        return call.end()
    before = masked[:start].rstrip()
    after = masked[end:].lstrip()
    if after.startswith((".", "->", "{", "(", "[", "++", "--", "::")):
        return None
    if before.endswith(("++", "--")):
        return None
    if before.endswith("&") and not before.endswith("&&"):
        previous = before[:-1].rstrip()[-1:]
        if not (previous.isalnum() or previous in ")]_"):
            # The address of the object.
            return None
    if re.match(r"(?:[-+*/%&|^]|<<|>>)?=(?!=)", after):
        return None
    if before[-1:] == "<" and after[:1] == ">":
        return None
    if before[-1:] in _OPERATORS or after[:1] in _OPERATORS:
        return end
    if before[-1:] == "[" and after[:1] == "]":
        return end
    if after[:1] == ")" and _CONDITION_RE.search(before):
        return end
    return None
