"""The CrossGL scalar type of an OpenCL C expression built from literals, typed operands and arithmetic.

Overloaded built-ins such as ``rotate(x, 3)`` and ``popcount(x + 1)`` take the type of each argument, so an argument
that is a literal or an arithmetic expression needs a type of its own. This module gives one:

- an integer literal has the first type of its suffix's list (C17 6.4.4.1) that holds it: ``int`` then ``long``
  for a decimal literal without a suffix, ``int``, ``uint``, ``long``, ``ulong`` for an octal or hexadecimal one, and
  the unsigned or ``long`` types for the ``u`` and ``l`` suffixes;
- a floating-point literal is ``double``, or ``float`` with an ``f`` suffix and ``half`` with ``h`` (OpenCL C 3.0
  section 6.1.1);
- unary ``+``, ``-`` and ``~`` and the shifts have the promoted type of their (left) operand, and the other
  arithmetic and bitwise operators have the type of the usual arithmetic conversions of their operands (C17 6.3.1.8,
  which OpenCL C 3.0 section 6.4 adopts for scalars), after the integer promotions of ``char`` and ``short`` to
  ``int``;
- the logical and relational operators of scalars have type ``int``;
- ``as_uint(x)`` and ``convert_uint(x)`` have the type they name, and a function whose arguments all have its own type,
  such as ``clamp``, has theirs. A literal among them is converted to the type of the others.

Any other expression, and any operand whose type the converter does not know, has no type (``None``).
"""

from __future__ import annotations

import re

from crosstl.backend.HIP.HipAst import BinaryOpNode, FunctionCallNode, UnaryOpNode

__all__ = ["opencl_scalar_type"]

_INTEGER_RANKS = {"8": 1, "16": 2, "32": 3, "64": 4}
_FLOAT_RANKS = {"f16": 1, "f32": 2, "f64": 3}
_INTEGER_LITERAL = re.compile(
    r"(?P<digits>0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)(?P<suffix>[uUlL]*)"
)
_FLOAT_LITERAL = re.compile(
    r"(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+"
    r"|0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)[pP][+-]?[0-9]+)(?P<suffix>[fFhH]?)"
)
_NAMED_TYPE = re.compile(r"(?:as|convert)_([a-z]+)(?:_sat)?(?:_rt[ezpn])?")
_OPERAND_FUNCTIONS = frozenset("""
    acos acosh add_sat asin asinh atan atan2 atanh bit_reverse bitselect cbrt ceil clamp clz copysign cos cosh ctz
    degrees erf erfc exp exp10 exp2 expm1 fabs fdim floor fma fmax fmin fmod hadd half_exp half_log half_sqrt hypot log
    log10 log1p log2 mad mad24 mad_hi mad_sat max maxmag min minmag mix mul24 mul_hi native_cos native_divide native_exp
    native_exp2 native_log native_log2 native_powr native_recip native_rsqrt native_sin native_sqrt native_tan
    nextafter popcount pow powr radians remainder rhadd rint rotate round rsqrt sign sin sinh smoothstep sqrt step
    sub_sat tan tanh trunc
    """.split())
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%", "&", "|", "^"})
_SHIFTS = frozenset({"<<", ">>"})
_INT_RESULTS = frozenset({"==", "!=", "<", ">", "<=", ">=", "&&", "||"})
_SCALAR = re.compile(r"[iu](?:8|16|32|64)|f(?:16|32|64)")
_SUFFIXES = frozenset({"", "u", "l", "ul", "lu", "ll", "ull", "llu"})
# (unsigned suffix, long suffix, decimal) -> the types an integer literal may take, in order (C17 6.4.4.1).
_LITERAL_TYPES = {
    (False, False, True): ("i32", "i64"),
    (False, False, False): ("i32", "u32", "i64", "u64"),
    (True, False, True): ("u32", "u64"),
    (True, False, False): ("u32", "u64"),
    (False, True, True): ("i64",),
    (False, True, False): ("i64", "u64"),
    (True, True, True): ("u64",),
    (True, True, False): ("u64",),
}


def opencl_scalar_type(converter, expression):
    """The CrossGL scalar type (``i32``, ``u64``, ``f32``, ...) of ``expression``, or ``None``."""
    if isinstance(expression, str):
        return _literal_type(expression.strip())
    if isinstance(expression, BinaryOpNode):
        left = _operand_type(converter, expression.left)
        right = _operand_type(converter, expression.right)
        if left is None or right is None:
            return None
        if expression.op in _INT_RESULTS:
            return "i32"
        if expression.op in _SHIFTS:
            return _promoted(left) if left[0] != "f" and right[0] != "f" else None
        if expression.op in _ARITHMETIC:
            return _usual_arithmetic_type(left, right)
        return None
    if isinstance(expression, UnaryOpNode):
        operand = _operand_type(converter, expression.operand)
        if operand is None:
            return None
        if expression.op == "!":
            return "i32"
        if expression.op in {"+", "-"} or (expression.op == "~" and operand[0] != "f"):
            return _promoted(operand)
    if isinstance(expression, FunctionCallNode):
        return _call_type(converter, expression)
    return None


def _call_type(converter, call):
    name, arguments = str(call.name), call.args or []
    if not arguments or converter.is_user_defined_function(name):
        return None
    named = _NAMED_TYPE.fullmatch(name)
    if named is not None:
        known = converter.convert_hip_type_to_crossgl(named[1])
        return known if _SCALAR.fullmatch(known) else None
    if name == "abs":
        # The magnitude of a signed integer has the unsigned type of the same size.
        value = _operand_type(converter, arguments[0])
        return value and value.replace("i", "u")
    if name not in _OPERAND_FUNCTIONS:
        return None
    typed = [argument for argument in arguments if not isinstance(argument, str)]
    typed = [a for a in typed if not isinstance(a, UnaryOpNode)] or arguments
    types = {_operand_type(converter, argument) for argument in typed}
    return types.pop() if len(types) == 1 else None


def _operand_type(converter, expression):
    known = converter.opencl_expression_vector_type(expression)
    if known is not None:
        return known if _SCALAR.fullmatch(known) else None
    return opencl_scalar_type(converter, expression)


def _literal_type(text):
    match = _INTEGER_LITERAL.fullmatch(text)
    if match is not None:
        suffix = match["suffix"].lower()
        if suffix not in _SUFFIXES:
            return None
        digits = match["digits"]
        decimal = digits == "0" or digits[0] != "0"
        if digits[:2].lower() == "0x":
            value = int(digits, 16)
        else:
            value = int(digits, 10 if decimal else 8)
        candidates = _LITERAL_TYPES[("u" in suffix, "l" in suffix, decimal)]
        for name in candidates:
            bits = int(name[1:])
            if value < 1 << (bits - 1 if name[0] == "i" else bits):
                return name
        return None
    match = _FLOAT_LITERAL.fullmatch(text)
    if match is not None:
        return {"": "f64", "f": "f32", "h": "f16"}[match["suffix"].lower()]
    return None


def _promoted(element):
    """``element`` after the integer promotions: 8- and 16-bit integers become ``int``."""
    if element[0] in "iu" and _INTEGER_RANKS[element[1:]] < 3:
        return "i32"
    return element


def _usual_arithmetic_type(left, right):
    if left[0] == "f" or right[0] == "f":
        floats = [name for name in (left, right) if name[0] == "f"]
        return max(floats, key=_FLOAT_RANKS.__getitem__)
    left, right = _promoted(left), _promoted(right)
    if left == right:
        return left
    left_rank, right_rank = _INTEGER_RANKS[left[1:]], _INTEGER_RANKS[right[1:]]
    if left[0] == right[0]:
        return left if left_rank > right_rank else right
    signed, unsigned = (left, right) if left[0] == "i" else (right, left)
    signed_rank, unsigned_rank = (
        (left_rank, right_rank) if left[0] == "i" else (right_rank, left_rank)
    )
    if unsigned_rank >= signed_rank:
        return unsigned
    # The signed type is wider, so it holds every value of the unsigned one.
    return signed
