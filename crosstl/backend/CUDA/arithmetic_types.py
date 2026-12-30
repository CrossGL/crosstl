"""The types that C++ gives to literals, operators and mathematical functions of scalars in CUDA and HIP programs."""

from __future__ import annotations

import re

from ...translator.integer_literals import IntegerLiteralError, integer_literal_parts

__all__ = [
    "arithmetic_type",
    "component_type",
    "function_type",
    "literal_type",
    "promoted_type",
]

_INTEGER = re.compile(r"(?:0[xX][0-9A-Fa-f']+|0[bB][01']+|\d[\d']*)[uUlL]*")
_FLOAT = re.compile(
    r"(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?(?P<suffix>[fFlL]?)"
)
_CHARACTER = re.compile(r"(?:u8)?'(?:\\(?:x[0-9A-Fa-f]+|[0-7]{1,3}|.)|[^'\\])'")
_LITERALS = {
    "int": "int",
    "uint": "unsigned int",
    "int64_t": "long long",
    "uint64_t": "unsigned long long",
}
_INTEGERS = {
    "int32_t": "int",
    "uint32_t": "unsigned int",
    "uint": "unsigned int",
    "unsigned": "unsigned int",
    "int64_t": "long long",
    "uint64_t": "unsigned long long",
    "size_t": "unsigned long long",
    "ulonglong": "unsigned long long",
    "ulong": "unsigned long long",
}
_NARROW = {
    *("bool", "char", "short", "uchar", "ushort", "int8_t", "uint8_t", "int16_t"),
    "uint16_t",
}
# From the smallest to the type that every other one converts to ([expr.arith.conv]).
_RANKS = ("int", "unsigned int", "long long", "unsigned long long", "float", "double")
_FLOAT_FUNCTIONS = re.compile(
    r"(?:a?(?:sin|cos|tan)h?|atan2|sinpi|cospi|r?sqrt|r?cbrt|exp(?:2|10|m1)?|log(?:2|10|1p)?|pow|fabs|fma|fmod|floor"
    r"|ceil|round|rint|trunc|fmin|fmax|hypot|erfc?|copysign|ldexp|remainder|saturate"
    r"|scalbl?n|frexp|modf|nexttoward|remquo|logb|nearbyint|nextafter|fdim|[lt]gamma)f"
)
_FUNCTIONS = re.compile(_FLOAT_FUNCTIONS.pattern.removesuffix("f"))
# How many arguments of a function choose between its versions for ``float`` and ``double``, where not all do.
_DECIDING = {
    **dict.fromkeys(("ldexp", "scalbn", "scalbln", "frexp", "modf", "nexttoward"), 1),
    "remquo": 2,
}
_RESULTS = {
    **dict.fromkeys(("ilogb", "ilogbf"), "int"),
    **dict.fromkeys(("lround", "lroundf", "lrint", "lrintf"), "long"),
    **dict.fromkeys(("llround", "llroundf", "llrint", "llrintf"), "long long"),
    **dict.fromkeys(("isnan", "isinf", "isfinite", "isnormal", "signbit"), "bool"),
}
_VECTOR_MAKERS = re.compile(
    r"make_((?:float|double|u?int|u?char|u?short|u?long|u?longlong|half)[1-4])"
)
_VECTOR = re.compile(
    r"(?P<kind>float|double|half|u?(?:char|short|int|longlong|long))(?:[1-4]|8|16)"
)
_COMPONENTS = {
    "uchar": "unsigned char",
    "ushort": "unsigned short",
    "longlong": "long long",
}
_SAME_AS_ARGUMENTS = frozenset({"min", "max", "abs"})


def literal_type(text):
    """The type of the literal ``text``, or ``None`` when it is not one of a number, a character or a ``bool``."""
    if text in ("true", "false"):
        return "bool"
    if _CHARACTER.fullmatch(text):
        return "char"
    number = _FLOAT.fullmatch(text)
    if number is not None:
        return "float" if number["suffix"] in ("f", "F") else "double"
    if _INTEGER.fullmatch(text) is None:
        return None
    try:
        parts = integer_literal_parts(text.replace("'", ""), legacy_octal=True)
    except IntegerLiteralError:
        return None
    return _LITERALS[parts[1]]


def _scalar(vtype):
    """``vtype`` as one of :data:`_RANKS`, or ``None`` when it is not a scalar that C++ computes with."""
    words = [
        word
        for word in str(vtype or "").replace("&", " ").split()
        if word not in ("const", "volatile", "constexpr", "static")
    ]
    name = " ".join(words)
    if name in _RANKS:
        return name
    if name in _INTEGERS:
        return _INTEGERS[name]
    if name in _NARROW:
        return "int"
    if not words or not set(words) <= {
        *("signed", "unsigned", "char", "short", "int", "long"),
    }:
        return None
    if "char" in words or "short" in words:
        return "int"
    kind = "long long" if "long" in words else "int"
    return f"unsigned {kind}" if "unsigned" in words else kind


def promoted_type(vtype):
    """The type of ``+x`` for an ``x`` of ``vtype``, or ``None`` when it is not a scalar."""
    return _scalar(vtype)


def arithmetic_type(left, right):
    """The type of ``x * y`` for scalars of the types ``left`` and ``right``, or ``None`` when one is not a scalar."""
    left, right = _scalar(left), _scalar(right)
    if left is None or right is None:
        return None
    return max(left, right, key=_RANKS.index)


def component_type(vtype, member):
    """The type of ``member`` of the vector type ``vtype``: ``unsigned int`` for ``x`` of a ``uint2``, or ``None``."""
    vector = _VECTOR.fullmatch(vtype)
    if vector is None:
        return None
    if member in ("x", "y", "z", "w") or re.fullmatch(r"[sS][0-9a-fA-F]", member):
        kind = vector["kind"]
        return _COMPONENTS.get(kind) or _INTEGERS.get(kind) or kind
    swizzled = re.fullmatch(r"[xyzw]{2,4}", member)
    return f"{vector['kind']}{len(member)}" if swizzled else None


def function_type(name, arguments):
    """The type that the library function ``name`` returns for ``arguments`` of the given types, or ``None``."""
    name = re.sub(r"^(?:::)?(?:std::)?", "", name)
    if _FLOAT_FUNCTIONS.fullmatch(name):
        return "float"
    if name in _RESULTS:
        return _RESULTS[name]
    if _FUNCTIONS.fullmatch(name) and arguments:
        # The exponent of ``ldexp`` and a place for a second result take no part in the choice of the overload.
        arguments = arguments[: _DECIDING.get(name)]
        # An integer is converted to double ([c.math]).
        kinds = {_scalar(argument) for argument in arguments}
        if None in kinds:
            return None
        return "float" if kinds == {"float"} else "double"
    maker = _VECTOR_MAKERS.fullmatch(name)
    if maker is not None:
        return maker[1]
    if name in _SAME_AS_ARGUMENTS and arguments:
        result = arguments[0]
        for argument in arguments[1:]:
            result = arithmetic_type(result, argument)
        return arithmetic_type(result, result)
    return None
