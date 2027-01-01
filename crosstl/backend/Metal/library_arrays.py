"""Variables of the Metal library's fixed-size array type.

``array<float, 4> tile;`` (MSL 4, section 2.12) declares a variable that is subscripted like ``float tile[4]``, but it
is a class object: its name does not decay to a pointer. Argument inference needs the element type to give
``op(tile[j])`` the type of its argument.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Collection, Iterator

__all__ = ["library_array_declarations", "names_subscripted_storage"]

_ARRAY = re.compile(r"(?<![\w:.])(?:(?:::\s*)?metal\s*::\s*)?array\s*<")
_DECLARATOR = re.compile(
    r"\s*(?:const\s*)?&?\s*(?P<name>[A-Za-z_]\w*)\s*(?=[;={,()]|\[\[)"
)
_MATRIX = re.compile(r"(?:(?:::\s*)?metal\s*::\s*)?(?:float|half)[234]x[234]")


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
    # Matches end with array, optional whitespace and "<". The first "<"
    # after the final spelling bounds all matches. If that spelling has
    # no opening angle, only earlier angles can introduce a type.
    last = code.rfind("array")
    if last < 0:
        return
    angle = code.find("<", last)
    if angle < 0:
        angle = code.rfind("<", 0, last)
    for match in _ARRAY.finditer(code, 0, angle + 1):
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


def names_subscripted_storage(
    preprocessor: Any, type_text: str, array_suffix: str, subscripts: int
) -> bool:
    """Whether a member ``type_text m array_suffix`` with ``subscripts`` indices names an object a reference can bind.

    ``float v[3]`` needs its one index, ``array<float, 3> v`` takes none or one, and one more index names the column
    of a matrix. The components of a vector are no objects: MSL does not bind a reference to one.
    """
    least = array_suffix.count("[")
    most, element = least, type_text.strip()
    while (nested := _ARRAY.match(element)) is not None:
        inner = _array_arguments(preprocessor, element, nested.end() - 1)
        if inner is None or element[inner[1] :].strip():
            break
        element, most = inner[0], most + 1
    if _MATRIX.fullmatch(element):
        most += 1
    return least <= subscripts <= most
