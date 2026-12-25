"""The constants of ``metal::numeric_limits<T>``.

``numeric_limits<T>::max()`` and the other functions become values where they are called. The members the Metal
Standard Library declares as constants (``numeric_limits<float>::min_exponent``, ``numeric_limits<T>::digits``) are
``int`` or ``bool`` constant expressions that size arrays and select branches, so concrete code gets their values
here. The values are those of the C++ ``<limits>`` header for the format of each type ([numeric.limits.members]).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = ["fold_numeric_limits_constants", "numeric_limits_constant_template_names"]

# Type -> digits, digits10, max_digits10, min_exponent, min_exponent10, max_exponent, max_exponent10.
_FLOATING = {
    "half": (11, 3, 5, -13, -4, 16, 4),
    "bfloat": (8, 2, 4, -125, -37, 128, 38),
    "float": (24, 6, 9, -125, -37, 128, 38),
}
_FLOATING_MEMBERS = (
    "digits",
    "digits10",
    "max_digits10",
    "min_exponent",
    "min_exponent10",
    "max_exponent",
    "max_exponent10",
)
# Type -> width and whether it is signed.
_INTEGRAL = {
    "bool": (1, False),
    "char": (8, True),
    "int8_t": (8, True),
    "uchar": (8, False),
    "uint8_t": (8, False),
    "short": (16, True),
    "int16_t": (16, True),
    "ushort": (16, False),
    "uint16_t": (16, False),
    "int": (32, True),
    "int32_t": (32, True),
    "uint": (32, False),
    "uint32_t": (32, False),
    "long": (64, True),
    "int64_t": (64, True),
    "ptrdiff_t": (64, True),
    "ulong": (64, False),
    "uint64_t": (64, False),
    "size_t": (64, False),
}
_FLAGS = {
    "is_specialized": (True, True),
    "is_integer": (False, True),
    "is_exact": (False, True),
    "has_infinity": (True, False),
    "has_quiet_NaN": (True, False),
    "has_signaling_NaN": (True, False),
}

_MEMBERS = frozenset((*_FLOATING_MEMBERS, *_FLAGS, "is_signed", "radix"))

_USE_RE = re.compile(
    r"(?<![\w.:])(?:::\s*)?(?:metal\s*::\s*)?numeric_limits\s*<\s*(?P<type>[A-Za-z_]\w*)\s*>\s*::\s*"
    r"(?P<member>[A-Za-z_]\w*)\b(?!\s*\()"
)


def _value(type_name: str, member: str):
    """The value of ``numeric_limits<type_name>::member``, or ``None`` for a type or a member not known."""

    floating = _FLOATING.get(type_name)
    integral = _INTEGRAL.get(type_name)
    if floating is None and integral is None:
        return None
    if member in _FLAGS:
        return _FLAGS[member][integral is not None]
    if member == "is_signed":
        return floating is not None or integral[1]
    if member == "radix":
        return 2
    if member not in _FLOATING_MEMBERS:
        return None
    if floating is not None:
        return floating[_FLOATING_MEMBERS.index(member)]
    digits = integral[0] - integral[1]
    # Every power of ten below 2^digits is exact; 30103 / 100000 is log10(2).
    return {"digits": digits, "digits10": digits * 30103 // 100000}.get(member, 0)


def numeric_limits_constant_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the ``templates`` that read a constant of ``numeric_limits`` at one of their parameters.

    Its value is known in each instantiation only, so the calls of such a template are instantiated.
    """

    if "numeric_limits" not in code:
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    return {
        template.name
        for template in templates
        if any(
            match.group("type") in template.template_parameters
            and match.group("member") in _MEMBERS
            for match in _USE_RE.finditer(masked, *template.span)
        )
    }


def fold_numeric_limits_constants(preprocessor: Any, code: str) -> str:
    """``code`` with the constant members of ``numeric_limits`` for built-in types replaced by their values."""

    if "numeric_limits" not in code:
        return code
    ignored = preprocessor._find_comment_and_literal_spans(code)
    replacements = []
    for match in _USE_RE.finditer(code):
        if preprocessor._containing_span(match.start(), ignored) is not None:
            continue
        value = _value(match.group("type"), match.group("member"))
        if value is None:
            continue
        text = str(value).lower()
        replacements.append((*match.span(), f"({text})" if text[0] == "-" else text))
    return preprocessor._apply_text_replacements(code, replacements)
