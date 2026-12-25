"""Values of enumerators that template constraints name, as in ``enable_if_t<MODE == LOAD_ABS, bool>``.

Which overload a call selects depends on the numbers, and the preprocessor reads the source before it has a syntax
tree. An enumerator without a value is one more than the previous one, and the first is zero ([dcl.enum]/2).
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["enumerator_values", "with_enumerator_values"]

_ENUM_RE = re.compile(
    r"\benum(?P<scoped>\s+(?:class|struct))?(?:\s+(?P<name>[A-Za-z_]\w*))?\s*(?::(?!:)[^{};]*)?\{"
)
_NAME_RE = re.compile(r"(?<![\w.])(?:::\s*)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*")
_ATTRIBUTE_RE = re.compile(r"\[\[.*?\]\]", re.DOTALL)


def enumerator_values(preprocessor: Any, code: str) -> dict[str, int]:
    """The value of each enumerator of ``code``, by its name and by ``Enumeration::name``.

    A name that enumerations of several scopes give different values is left out.
    """
    values: dict[str, int] = {}
    conflicting: set[str] = set()
    if "enum" not in code:
        return values
    ignored = preprocessor._find_comment_and_literal_spans(code)
    for match in _ENUM_RE.finditer(code):
        if preprocessor._containing_span(match.start(), ignored) is not None:
            continue
        end = preprocessor._find_matching_brace(code, match.end() - 1)
        if end is None:
            continue
        body = preprocessor._strip_template_argument_comments(
            code[match.end() : end - 1]
        )
        own: dict[str, int] = {}
        for name, value in _enumerators(preprocessor, body, values, own):
            own[name] = value
            keys = [] if match.group("scoped") else [name]
            if match.group("name"):
                keys.append(f"{match.group('name')}::{name}")
            for key in keys:
                if values.setdefault(key, value) != value:
                    conflicting.add(key)
    for key in conflicting:
        del values[key]
    return values


def _enumerators(preprocessor: Any, body: str, outer: Any, own: dict[str, int]):
    following = 0
    for part in preprocessor._split_top_level_commas(_ATTRIBUTE_RE.sub("", body)):
        name, equals, expression = part.partition("=")
        if not name.strip().isidentifier():
            continue
        if equals:
            valid, value = preprocessor._evaluate_static_integral_expression(
                with_enumerator_values(expression.strip(), {**outer, **own})
            )
            if not valid or value is None:
                # The enumerators after it count from this one.
                return
            following = value
        yield name.strip(), following
        following += 1


def with_enumerator_values(expression: str, values: dict[str, int]) -> str:
    """``expression`` with the enumerators in it as numbers."""
    if not values:
        return expression

    def number(match: re.Match[str]) -> str:
        path = [part.strip() for part in match.group(0).split("::") if part.strip()]
        for key in ("::".join(path[-2:]), path[-1] if len(path) == 1 else ""):
            if key in values:
                return str(values[key])
        return match.group(0)

    return _NAME_RE.sub(number, expression)
