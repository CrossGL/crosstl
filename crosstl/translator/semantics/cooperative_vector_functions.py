"""The operators and functions of the elements of long vectors, for :mod:`.cooperative_vectors`.

A form names the parameters and gives the value of one element, where ``T`` is the element type.
"""

from __future__ import annotations

__all__ = [
    "COMPARING_FUNCTIONS",
    "COMPARISONS",
    "ELEMENTWISE",
    "OPERATORS",
    "PREDICATES",
    "REDUCTIONS",
    "REINTERPRETATIONS",
]

OPERATORS = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "divide",
    "%": "mod",
    "&": "and",
    "|": "or",
    "^": "xor",
    "<<": "shift_left",
    ">>": "shift_right",
}
# The operators whose value is a vector of ``bool``.
COMPARISONS = {
    "==": "equal",
    "!=": "not_equal",
    "<": "less",
    "<=": "less_equal",
    ">": "greater",
    ">=": "greater_equal",
    "&&": "both",
    "||": "either",
}
_UNARY = """abs acos acosh asin asinh atan atanh bitCount bitfieldReverse ceil cos cosh degrees exp exp2 floor fract
inversesqrt log log10 log2 radians round roundEven saturate sign sin sinh sqrt tan tanh trunc""".split()
_BINARY = "atan2 ldexp max min pow step".split()
ELEMENTWISE = {
    **{name: ("a", f"{name}(a)") for name in _UNARY},
    **{name: ("ab", f"{name}(a, b)") for name in _BINARY},
    "atan2": ("ab", "atan(a, b)"),
    "clamp": ("abc", "clamp(a, b, c)"),
    "exp10": ("a", "pow(T(10.0), a)"),
    "fma": ("abc", "a * b + c"),
    "fmod": ("ab", "a - b * trunc(a / b)"),
    "mad": ("abc", "a * b + c"),
    "mix": ("abc", "a + (b - a) * c"),
    "mod": ("ab", "a - b * floor(a / b)"),
    "rcp": ("a", "T(1.0) / a"),
    "smoothstep": ("abc", "smoothstep(a, b, c)"),
}
# GLSL's names for them.
COMPARING_FUNCTIONS = {
    "equal": "==",
    "greaterThan": ">",
    "greaterThanEqual": ">=",
    "lessThan": "<",
    "lessThanEqual": "<=",
    "notEqual": "!=",
}
# The functions whose value is a vector of ``bool``.
PREDICATES = {name: ("a", f"{name}(a)") for name in ("isnan", "isinf", "isfinite")}
PREDICATES["isfinite"] = ("a", "!(isnan(a) || isinf(a))")
PREDICATES["not"] = ("a", "!a")
# The functions that give the bits of an element another type, with that type.
REINTERPRETATIONS = {
    "floatBitsToInt": "int",
    "floatBitsToUint": "uint",
    "intBitsToFloat": "float",
    "uintBitsToFloat": "float",
    "asfloat": "float",
    "asint": "int",
    "asuint": "uint",
}
# The functions that join the elements: the parameters, the first value and the value after each element.
REDUCTIONS = {
    "all": ("a", "true", "r && a"),
    "any": ("a", "false", "r || a"),
    "dot": ("ab", "T(0)", "r + a * b"),
}
