"""Argument types as template argument deduction compares them.

Deduction matches a parameter type against the type of the call argument
([temp.deduct.call]).  Two spellings of the same type must therefore compare
equal: a struct-scoped member alias such as ``Frag_float_8_8::frag_type`` denotes
the type it names, and a Metal vector or matrix shorthand such as ``half2`` or
``float3x2`` is ``metal::vec<half, 2>`` or ``metal::matrix<float, 3, 2>`` (Metal
Shading Language Specification, sections 2.2 and 2.3).
"""

from __future__ import annotations

import re
from typing import Any

_VECTOR_SHORTHAND_RE = re.compile(
    r"(bool|char|uchar|short|ushort|int|uint|long|ulong|half|float|bfloat)([234])"
)
_VECTOR_TEMPLATE_RE = re.compile(r"((?:::)?(?:metal::)?)vec<.*>")
_MATRIX_SHORTHAND_RE = re.compile(r"(half|float)([234])x([234])")
_MATRIX_TEMPLATE_RE = re.compile(r"((?:::)?(?:metal::)?)matrix<.*>")
_LIBRARY_ARRAY_RE = re.compile(r"\s*(?:metal::)?array\s*<")
_ARRAY_EXTENT_RE = re.compile(r"\[([^\[\]]*)\]")


def deduction_argument_type(
    preprocessor: Any,
    parameter_type: str,
    argument_type: str,
    structs_by_name: dict[str, Any] | None,
) -> str:
    """Return ``argument_type`` spelled so it can be matched to ``parameter_type``."""
    resolved = canonicalize_qualified_argument_type(
        preprocessor, argument_type, structs_by_name
    )
    return vector_argument_for_parameter(parameter_type, resolved)


def vector_argument_for_parameter(parameter_type: str, argument_type: str) -> str:
    """Spell a vector shorthand argument as the ``vec<T, N>`` form a parameter uses.

    ``thread vec<U, 2>&`` deduces ``U = half`` from a ``half2`` argument, and
    ``matrix<T, A, B>`` its three from a ``float3x2``.  The expansion uses the
    parameter's own qualification, and any other argument is returned unchanged.
    """
    matrix = _MATRIX_SHORTHAND_RE.fullmatch(argument_type.strip())
    template = _MATRIX_TEMPLATE_RE.fullmatch(parameter_type.strip())
    if matrix is not None and template is not None:
        return f"{template.group(1)}matrix<{','.join(matrix.groups())}>"
    shorthand = _VECTOR_SHORTHAND_RE.fullmatch(argument_type.strip())
    template = _VECTOR_TEMPLATE_RE.fullmatch(parameter_type.strip())
    if shorthand is None or template is None:
        return argument_type
    return f"{template.group(1)}vec<{shorthand.group(1)},{shorthand.group(2)}>"


_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")


def canonicalize_qualified_argument_type(
    preprocessor: Any,
    type_text: str,
    structs_by_name: dict[str, Any] | None,
) -> str:
    """Return ``type_text`` with its struct-scoped member type names resolved.

    Template argument deduction compares a parameter type with the type of the
    argument ([temp.deduct.call]), and a name such as ``Frag_float_8_8::frag_type``
    denotes the type its member alias names.  An argument typed through the
    return type of another struct's method keeps such a qualified name, so it is
    resolved here through the structs it names before it is matched.  Only the
    structs whose names occur in ``type_text`` take part, and a name that does
    not resolve is returned unchanged for the existing diagnostics.
    """
    if "::" not in type_text or not structs_by_name:
        return type_text
    resolved = type_text
    # Each pass resolves the owners named so far; a member alias whose target
    # names a further struct is resolved by the next pass.
    for _ in range(8):
        if "::" not in resolved:
            break
        named = _structs_named_in(preprocessor, resolved, structs_by_name)
        if not named:
            break
        updated = preprocessor._canonicalize_qualified_struct_type_aliases(
            resolved, named
        )
        updated = preprocessor._normalize_template_argument_text(updated)
        if not updated or updated == resolved:
            break
        resolved = updated
    return resolved


def _structs_named_in(
    preprocessor: Any, type_text: str, structs_by_name: dict[str, Any]
) -> list[Any]:
    identifiers = set(_IDENTIFIER_RE.findall(type_text))
    named: list[Any] = []
    for name in sorted(structs_by_name):
        struct = structs_by_name[name]
        owners = {struct.name}
        specialization = preprocessor._materialized_struct_specializations.get(
            struct.name
        )
        if specialization is not None:
            owners.add(specialization[0])
        if owners & identifiers:
            named.append(struct)
    return named


def deduced_array_extents(expected, actual, template_parameters):
    """The ``(parameter, extent)`` pairs that the array type ``actual`` gives the sizes in ``expected``, or ``None``.

    ``template <typename T, size_t N> T sum(thread const T (&v)[N])`` has the parameter type ``T[N]``, and an argument
    ``float[4]`` makes ``N`` 4. ``None`` means that the arrays have different numbers of dimensions.
    """
    wanted, given = (
        _ARRAY_EXTENT_RE.findall(text[text.index("[") :]) for text in (expected, actual)
    )
    if len(wanted) != len(given):
        return None
    return [
        (parameter.strip(), extent.strip())
        for parameter, extent in zip(wanted, given)
        if parameter.strip() in template_parameters and extent.strip()
    ]


def plain_array_type(preprocessor: Any, type_text: str) -> str:
    """``float[2][3]`` for ``array<array<float, 3>, 2>``, which holds the same elements; other types as they are."""
    match = _LIBRARY_ARRAY_RE.match(type_text)
    end = (
        preprocessor._find_matching_angle(type_text, match.end() - 1) if match else None
    )
    if end is None or type_text[end + 1 :].strip():
        return type_text
    arguments = preprocessor._split_top_level_commas(type_text[match.end() : end])
    if len(arguments) != 2:
        return type_text
    element, *extents = plain_array_type(preprocessor, arguments[0].strip()).split("[")
    return "[".join([f"{element.strip()}[{arguments[1].strip()}]", *extents])
