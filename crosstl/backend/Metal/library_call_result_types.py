"""Result types of Metal standard library calls whose arguments all have one type.

Constrained overload resolution needs the type of each call argument, and an ``auto`` local needs the type of its
initializer. ``call_result_types.py`` types calls to source functions but refuses Metal library names, whose
overloads are not in the source. Most library math, integer and relational functions have one overload per
scalar and vector type ``T`` that takes only ``T`` arguments and returns ``T`` (MSL 4.0, sections 6.4, 6.5 and
6.6). A call whose arguments all have that one type ``T`` selects that overload, so its type is ``T``::

    auto n = max(x, 1L);        // long when x is long
    auto r = min(n - 1, y / s); // long

Mixed argument types stay untyped: they select a scalar-broadcast overload, an implicit conversion or nothing.
The call stays untyped as well when the source declares a function of that name anywhere: such a declaration may
be a better candidate than the library's, and :func:`infer_library_call_result_type` cannot rank it.
The packing functions of section 6.16 have one overload each, so the name alone gives their type.
``absdiff`` is not listed because it returns the unsigned type. Every name, arity and type listed here was
checked with ``static_assert(is_same_v<decltype(f(T(1), ...)), T>)`` in the Metal compiler.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from .scalar_type_identity import canonical_scalar_type_spelling

__all__ = [
    "LIBRARY_SAME_TYPE_FUNCTIONS",
    "LIBRARY_TYPED_FUNCTIONS",
    "PACKING_RESULT_TYPES",
    "library_call_result_type",
]

_INTEGER_SCALARS = ("char", "uchar", "short", "ushort", "int", "uint", "long", "ulong")
_FLOATING_SCALARS = ("half", "float")


def _with_vectors(scalars: Sequence[str]) -> frozenset[str]:
    return frozenset(
        list(scalars) + [f"{scalar}{width}" for scalar in scalars for width in "234"]
    )


_INTEGER_TYPES = _with_vectors(_INTEGER_SCALARS)
_FLOATING_TYPES = _with_vectors(_FLOATING_SCALARS)
_NUMERIC_TYPES = _INTEGER_TYPES | _FLOATING_TYPES

_UNARY_FLOATING = (
    "acos acosh asin asinh atan atanh ceil cos cosh cospi dfdx dfdy exp exp10 exp2 fabs floor fract fwidth log log10 "
    "log2 rint round rsqrt saturate sign sin sinh sinpi sqrt tan tanh tanpi trunc"
)
_BINARY_FLOATING = "atan2 copysign fdim fmax fmin fmod pow powr step"
_TERNARY_FLOATING = "fma fmax3 fmedian3 fmin3 mix smoothstep"
_UNARY_INTEGER = "clz ctz popcount reverse_bits"
_BINARY_INTEGER = "addsat hadd mulhi rhadd rotate subsat"

# name -> (argument count, the argument types T for which `T name(T, ...)` exists).
LIBRARY_SAME_TYPE_FUNCTIONS: dict[str, tuple[int, frozenset[str]]] = {
    **{name: (1, _FLOATING_TYPES) for name in _UNARY_FLOATING.split()},
    **{name: (2, _FLOATING_TYPES) for name in _BINARY_FLOATING.split()},
    **{name: (3, _FLOATING_TYPES) for name in _TERNARY_FLOATING.split()},
    **{name: (1, _INTEGER_TYPES) for name in _UNARY_INTEGER.split()},
    **{name: (2, _INTEGER_TYPES) for name in _BINARY_INTEGER.split()},
    "abs": (1, _NUMERIC_TYPES),
    "max": (2, _NUMERIC_TYPES),
    "min": (2, _NUMERIC_TYPES),
    "clamp": (3, _NUMERIC_TYPES),
    "max3": (3, _NUMERIC_TYPES),
    "median3": (3, _NUMERIC_TYPES),
    "min3": (3, _NUMERIC_TYPES),
}

# The packing functions of 8-, 10- and 16-bit components, each with one overload (MSL 4.1 section 6.16).
PACKING_RESULT_TYPES: dict[str, str] = {
    **{
        f"unpack_{form}_to_{scalar}": f"{scalar}{2 if form.endswith('2x16') else 4}"
        for form in (
            "unorm4x8 snorm4x8 unorm4x8_srgb unorm2x16 snorm2x16 unorm10a2 snorm10a2"
        ).split()
        for scalar in ("float", "half")
    },
    **{
        f"pack_{scalar}_to_{form}": "uint"
        for form in (
            "unorm4x8 snorm4x8 srgb_unorm4x8 unorm2x16 snorm2x16 unorm10a2 snorm10a2"
        ).split()
        for scalar in ("float", "half")
    },
}
# Every library function whose result this module types.
LIBRARY_TYPED_FUNCTIONS = frozenset(LIBRARY_SAME_TYPE_FUNCTIONS) | frozenset(
    PACKING_RESULT_TYPES
)

_QUALIFIER_RE = re.compile(r"\s+")


def library_call_result_type(
    qualifiers: Sequence[str],
    name: str,
    arguments: Sequence[str],
    infer_operand: Callable[[str], str | None],
) -> str | None:
    """The type of ``name(arguments)`` when it selects the library overload ``T name(T, ...)``.

    ``qualifiers`` are the callee's namespace components: none, or ``metal``. The caller has already checked that
    the source declares no function ``name``.
    """

    if [_QUALIFIER_RE.sub("", part) for part in qualifiers] not in ([], ["metal"]):
        return None
    if name in PACKING_RESULT_TYPES and len(arguments) == 1:
        return PACKING_RESULT_TYPES[name]
    signature = LIBRARY_SAME_TYPE_FUNCTIONS.get(name)
    if signature is None or len(arguments) != signature[0]:
        return None
    result: str | None = None
    for argument in arguments:
        inferred = infer_operand(argument)
        if not inferred:
            return None
        canonical = canonical_scalar_type_spelling(inferred.strip())
        if canonical not in signature[1] or result not in (None, canonical):
            return None
        result = canonical
    return result
