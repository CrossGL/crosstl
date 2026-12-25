"""Limits that a program gives its own types: specializations of ``_numeric_limits_impl``.

``metal::numeric_limits<T>`` derives from ``metal::_numeric_limits_impl<T>`` in Apple's ``<metal_limits>``, so a source
that specializes the second one, as Metal programs do for index-value pairs and software floats::

    template <typename T> struct _numeric_limits_impl<indexed<T>> { static constexpr indexed<T> lowest() { ... } };

makes ``numeric_limits<indexed<float>>::lowest()`` a call of its own function. The library declares the primary template
where the source does not show it. :func:`name_numeric_limits_specializations` declares it and names it in each use
whose argument the source specializes; all other uses keep the library's limits.
"""

import re
from typing import Any, List, Tuple

__all__ = ["name_numeric_limits_specializations"]

_IMPLEMENTATION = "_numeric_limits_impl"
_SPECIALIZATION_RE = re.compile(
    rf"\btemplate\s*<(?P<parameters>[^;{{}}]*)>\s*(?:struct|class)\s+(?:::)?(?:metal\s*::\s*)?{_IMPLEMENTATION}\s*(?P<open><)"
)
_PRIMARY_RE = re.compile(
    rf"\b(?:struct|class)\s+{_IMPLEMENTATION}\s*(?:final\s*)?[:;{{]"
)
_USE_RE = re.compile(
    r"(?<![\w:])(?:::\s*)?(?:metal\s*::\s*)?numeric_limits\s*(?P<open><)"
)
_NAME_RE = re.compile(r"(?:::)?(?:[A-Za-z_]\w*\s*::\s*)*([A-Za-z_]\w*)")


def _argument_name(argument: str) -> str:
    match = _NAME_RE.match(argument.strip())
    return match.group(1) if match else ""


def name_numeric_limits_specializations(preprocessor: Any, code: str) -> str:
    """``code`` with ``numeric_limits<S>`` as ``_numeric_limits_impl<S>`` for each ``S`` that the source specializes."""
    if _IMPLEMENTATION not in code:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    specialized = set()
    first = None
    for match in _SPECIALIZATION_RE.finditer(masked):
        close = preprocessor._find_matching_angle(code, match.start("open"))
        if close is None:
            continue
        name = _argument_name(code[match.end("open") : close])
        if name in re.findall(r"\w+", match.group("parameters")):
            continue
        specialized.add(name)
        first = match.start() if first is None else first
    if first is None:
        return code
    replacements: List[Tuple[int, int, str]] = []
    if not _PRIMARY_RE.search(masked):
        replacements.append(
            (first, first, f"template <typename T> struct {_IMPLEMENTATION};\n")
        )
    for match in _USE_RE.finditer(masked):
        close = preprocessor._find_matching_angle(code, match.start("open"))
        if close is None:
            continue
        argument = code[match.end("open") : close].strip()
        source = preprocessor._materialized_struct_specializations.get(argument)
        if source is not None:
            argument = f"{source[0]}<{', '.join(source[1])}>"
        if _argument_name(argument) in specialized:
            replacements.append(
                (match.start(), close + 1, f"{_IMPLEMENTATION}<{argument}>")
            )
    return preprocessor._apply_text_replacements(code, replacements)
