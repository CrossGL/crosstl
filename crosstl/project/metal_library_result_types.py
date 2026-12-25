"""Result types of Metal standard library calls, for typing a call argument such as ``max(a, b)`` or ``dot(n, l)``.

A rule applies only when the arguments select one overload without an implicit conversion between scalar types
(MSL 4, sections 6.4 to 6.17): ``max(half, float)`` stays untyped. A vector with scalars of its element type selects
the overload that takes the scalar for each component.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Sequence

from crosstl.backend.Metal.library_call_result_types import (
    LIBRARY_SAME_TYPE_FUNCTIONS,
    PACKING_RESULT_TYPES,
)

__all__ = ["library_result_type"]

Infer = Callable[[str], "str | None"]

_FLOATING = frozenset({"half", "float", "bfloat16_t"})
_QUALIFIED_RE = re.compile(
    r"(?:::)?(?:metal::)?(?:(?:fast|precise)::)?(?P<name>[A-Za-z_]\w*)"
)
# name -> argument count. The result has the common type of the arguments.
_SAME_TYPE = {
    **{name: count for name, (count, _types) in LIBRARY_SAME_TYPE_FUNCTIONS.items()},
    **dict.fromkeys("mul24 reflect cross".split(), 2),
    **dict.fromkeys("mad24 mad_hi mad_sat faceforward".split(), 3),
    "normalize": 1,
}
# The result has the type of the first argument.
_FIRST_ARGUMENT = {
    "extract_bits": 3,
    "frexp": 2,
    "insert_bits": 4,
    "ldexp": 2,
    "modf": 2,
    "refract": 3,
    "select": 3,
    "sincos": 2,
}
# The result is the element type of floating vectors that have one type.
_ELEMENT = {
    "distance": 2,
    "distance_squared": 2,
    "dot": 2,
    "length": 1,
    "length_squared": 1,
}
# A bool for each component.
_CLASSIFICATIONS = frozenset(
    "isfinite isinf isnan isnormal isordered isunordered not signbit".split()
)
_UNSIGNED = {"char": "uchar", "short": "ushort", "int": "uint", "long": "ulong"}
_ATOMIC_VALUE_RE = re.compile(
    r"atomic_(?:load|exchange|fetch_(?:add|sub|max|min|and|or|xor))_explicit"
)
_ATOMIC_TYPE_RE = re.compile(
    r"\b(?:metal::)?atomic(?:_(?P<name>\w+)|<\s*(?P<argument>\w+)\s*>)"
)
_MATRIX_RE = re.compile(
    r"(?:metal::)?(?P<scalar>half|float)(?P<columns>[2-4])x(?P<rows>[2-4])"
)


def _common_type(pre: Any, types: Sequence[str]) -> str | None:
    """The one type of all arguments, or the vector type that the scalar arguments are broadcast to."""
    shapes = [pre._scalar_and_width(text) for text in types]
    if None in shapes or len({scalar for scalar, _width in shapes}) != 1:
        return None
    widths = {width for _scalar, width in shapes}
    if len(widths - {1}) > 1:
        return None
    return types[max(range(len(types)), key=lambda index: shapes[index][1])]


def _vector(scalar: str, width: int) -> str:
    return scalar if width == 1 else f"{scalar}{width}"


def _value(pre: Any, inferred: str | None) -> str | None:
    if inferred is None or "*" in inferred or "[" in inferred:
        return None
    return pre._normalize_inferred_type(inferred.rstrip("& ")) or None


def _atomic_result_type(name: str, pointer: str | None) -> str | None:
    if pointer is None:
        return None
    if name.startswith("atomic_compare_exchange"):
        return "bool"
    match = _ATOMIC_TYPE_RE.search(pointer)
    return (match["name"] or match["argument"]) if match is not None else None


def _matrix_result_type(name: str, argument: str) -> str | None:
    matrix = _MATRIX_RE.fullmatch(argument)
    if matrix is None:
        return None
    if name == "transpose":
        return f"{matrix['scalar']}{matrix['rows']}x{matrix['columns']}"
    return matrix["scalar"] if matrix["rows"] == matrix["columns"] else None


def library_result_type(
    pre: Any, callee: str, arguments: Sequence[str], infer: Infer
) -> str | None:
    """The type of ``callee(arguments)``, or None. The caller checked that the source defines no such function."""
    match = _QUALIFIED_RE.fullmatch(re.sub(r"\s+", "", callee))
    if match is None or not arguments:
        return None
    name = match["name"]
    if name in PACKING_RESULT_TYPES and len(arguments) == 1:
        return PACKING_RESULT_TYPES[name]
    if _ATOMIC_VALUE_RE.fullmatch(name) or name.startswith("atomic_compare_exchange"):
        return _atomic_result_type(name, infer(arguments[0]))
    if name in pre._METAL_FIRST_ARG_TYPED_GROUP_BUILTINS:
        return _value(pre, infer(arguments[0]))
    known = _SAME_TYPE.get(name) or _FIRST_ARGUMENT.get(name) or _ELEMENT.get(name)
    if known is None and name not in _CLASSIFICATIONS | {
        "absdiff",
        "all",
        "any",
        "determinant",
        "transpose",
    }:
        return None
    if known is not None and len(arguments) != known:
        return None
    first = _value(pre, infer(arguments[0]))
    if first is None:
        return None
    if name in {"determinant", "transpose"}:
        return _matrix_result_type(name, first)
    shape = pre._scalar_and_width(first)
    if shape is None:
        return None
    if name in {"all", "any"}:
        return "bool"
    if name in _CLASSIFICATIONS:
        return _vector("bool", shape[1])
    if name in _FIRST_ARGUMENT:
        if name in {"insert_bits", "refract", "select"}:
            return first if _value(pre, infer(arguments[1])) == first else None
        return first
    types = [first, *(_value(pre, infer(argument)) for argument in arguments[1:])]
    if None in types:
        return None
    if name in _ELEMENT:
        return shape[0] if len(set(types)) == 1 and shape[0] in _FLOATING else None
    common = _common_type(pre, types)
    if common is None:
        return None
    if name == "absdiff":
        scalar, width = pre._scalar_and_width(common)
        return _vector(_UNSIGNED.get(scalar, scalar), width)
    accepted = LIBRARY_SAME_TYPE_FUNCTIONS.get(name)
    if accepted is not None:
        scalar, width = pre._scalar_and_width(common)
        if _vector(scalar, width) not in accepted[1] and scalar != "bfloat16_t":
            return None
    return common
