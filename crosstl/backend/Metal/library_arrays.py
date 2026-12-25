"""Variables of the Metal library's fixed-size array type.

``array<float, 4> tile;`` (MSL 4, section 2.12) declares a variable that is subscripted like ``float tile[4]``, but it
is a class object: its name does not decay to a pointer. Argument inference needs the element type to give
``op(tile[j])`` the type of its argument.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Collection, Iterator

__all__ = ["library_array_declarations"]

_ARRAY = re.compile(r"(?<![\w:.])(?:(?:::\s*)?metal\s*::\s*)?array\s*<")
_DECLARATOR = re.compile(
    r"\s*(?:const\s*)?&?\s*(?P<name>[A-Za-z_]\w*)\s*(?=[;={,()]|\[\[)"
)


def _array_arguments(
    preprocessor: Any, text: str, start: int
) -> tuple[str, int] | None:
    """The element type of the array type whose ``<`` is at ``start``, and the position after its ``>``."""
    end = preprocessor._find_matching_template_param_angle(text, start)
    if end is None:
        return None
    arguments = preprocessor._split_top_level_commas(text[start + 1 : end])
    if len(arguments) != 2:
        return None
    return arguments[0].strip(), end + 1


def library_array_declarations(
    preprocessor: Any,
    code: str,
    aggregates: Collection[str],
    aliased_element: Callable[[str, int], str],
) -> Iterator[tuple[str, str, int]]:
    """``(name, element type, position)`` of each variable or parameter of an array type in ``code``.

    Only an element that is a scalar, a vector, one of ``aggregates`` or an array of those is reported.
    ``aliased_element`` gives the type that an alias names at a position.
    """
    if "array" in aggregates:
        # The source declares its own.
        return
    for match in _ARRAY.finditer(code):
        found = _array_arguments(preprocessor, code, match.end() - 1)
        if found is None:
            continue
        element, end = found
        declarator = _DECLARATOR.match(code, end)
        if declarator is None:
            continue
        innermost = element
        while (nested := _ARRAY.match(innermost)) is not None:
            inner = _array_arguments(preprocessor, innermost, nested.end() - 1)
            if inner is None or inner[1] != len(innermost):
                break
            innermost = inner[0]
        innermost = preprocessor._normalize_inferred_type(innermost)
        if innermost.isidentifier() and innermost not in aggregates:
            aliased = aliased_element(innermost, match.start())
            if aliased != innermost and element.strip() == innermost:
                element = innermost = aliased
        if (
            preprocessor._is_metal_scalar_or_vector_type(innermost)
            or innermost in aggregates
        ):
            yield declarator.group("name"), element, match.start()
