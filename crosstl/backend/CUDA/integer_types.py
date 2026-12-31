"""The integer types of C++ and their arithmetic, for constants that the CUDA and HIP importers evaluate.

A constant is a pair of its value and its :class:`IntegerType`. The type decides the result: ``5u % -2`` is 5, because
the usual arithmetic conversions make the divisor unsigned ([expr.arith.conv]), and ``(unsigned char)5 % -2`` is 1,
because the promotion gives an ``int`` ([conv.prom]). ``long`` has 64 bits, as on 64-bit Linux. The value is ``None``
where C++ defines none, as for ``4 / 0``, or where it is not known here. Its type still counts in ``N ? 4 / N : 1u``.
The type is ``None`` where only the value is known, and no operator takes such a constant.
"""

from __future__ import annotations

import re

__all__ = [
    "BOOL",
    "INT",
    "IntegerType",
    "SIZE",
    "TypedText",
    "UNSIGNED",
    "binary_result",
    "common_type",
    "converted",
    "crossgl_integer_type",
    "integer_type",
    "integer_type_name",
    "literal",
    "promoted",
    "unary_result",
    "variable_type",
    "wrapped",
]


class _NotConstant(Exception):
    """The expression has no value that is known here."""


class TypedText(str):
    """The value of a template parameter as text, with the type ``vtype`` that the parameter declares.

    A literal has a type of its own: ``1u`` for an ``unsigned short`` would be an ``unsigned int``. ``is_converted``
    tells that the place of the value converts it to a type of its own, so that a literal is enough there.
    """

    # Without a ``__dict__``, which the walks of a program take for a node.
    __slots__ = ("is_converted", "vtype")

    def __new__(cls, text, vtype, is_converted=False):
        made = super().__new__(cls, text)
        made.vtype, made.is_converted = vtype, is_converted
        return made

    def __getnewargs__(self):
        return str.__str__(self), self.vtype, self.is_converted

    def crossgl(self, text):
        """The value in CrossGL with its type, for which ``text`` is the literal."""
        kind = variable_type(self.vtype)
        number = re.fullmatch(r"(-?\d+)[uU]?", self)
        if (
            self.is_converted
            or kind in (None, BOOL, INT, UNSIGNED)
            or number is None
            or not kind.holds(int(number[1]))
        ):
            return text
        if kind.bits < INT.bits:
            return f"{'i' if kind.is_signed else 'u'}{kind.bits}({text})"
        if int(number[1]) == -(1 << 63):
            return f"({number[1][:-1]}7l - 1)"
        return f"{number[1]}{'l' if kind.is_signed else 'ul'}"


class IntegerType(int):
    """An integer type: its number of bits, negative for a signed type."""

    __slots__ = ()

    @property
    def bits(self):
        return abs(self)

    @property
    def is_signed(self):
        return self < 0

    @property
    def size(self):
        """Its bytes."""
        return (self.bits + 7) // 8

    def holds(self, value):
        if self.is_signed:
            return -(1 << (self.bits - 1)) <= value < 1 << (self.bits - 1)
        return 0 <= value < 1 << self.bits


BOOL = IntegerType(1)
INT, UNSIGNED = IntegerType(-32), IntegerType(32)
LONG, SIZE = IntegerType(-64), IntegerType(64)
_NAMED = {
    "bool": BOOL,
    "size_t": SIZE,
    "ptrdiff_t": LONG,
    "uint": UNSIGNED,
    **{f"int{bits}_t": IntegerType(-bits) for bits in (8, 16, 32, 64)},
    **{f"uint{bits}_t": IntegerType(bits) for bits in (8, 16, 32, 64)},
}
_SPELLED = {8: "char", 16: "short", 32: "int", 64: "long"}
_CROSSGL = {
    "bool": BOOL,
    **{f"i{bits}": IntegerType(-bits) for bits in (8, 16, 32, 64)},
    **{f"u{bits}": IntegerType(bits) for bits in (8, 16, 32, 64)},
}
_KEYWORDS = frozenset({"char", "short", "int", "long", "signed", "unsigned"})
_QUALIFIERS = frozenset({"const", "volatile", "constexpr", "static"})
_COMPARISONS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
}
_ARITHMETIC = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "^": lambda a, b: a ^ b,
}


def integer_type(text):
    """The type that ``text`` names without its qualifiers, or ``None``."""
    words = str(text).split()
    if len(words) == 1 and words[0] in _NAMED:
        return _NAMED[words[0]]
    if not words or not set(words) <= _KEYWORDS:
        return None
    bits = 8 if "char" in words else 16 if "short" in words else 32
    if "long" in words:
        bits = 64
    return IntegerType(bits if "unsigned" in words else -bits)


def integer_type_name(kind):
    """How C++ spells ``kind``."""
    if kind == BOOL:
        return "bool"
    return f"{'signed' if kind.is_signed else 'unsigned'} {_SPELLED[kind.bits]}"


def crossgl_integer_type(text):
    """The integer type that CrossGL calls ``text``, or ``None``."""
    return _CROSSGL.get(str(text).strip())


def variable_type(text):
    """The integer type of a variable that is declared as ``text``, or ``None``: a reference names its object."""
    words = str(text).replace("&", " ").split()
    return integer_type(" ".join(word for word in words if word not in _QUALIFIERS))


def wrapped(value, kind):
    """``value`` in ``kind``, modulo two to the number of its bits."""
    if value is None:
        return None
    value %= 1 << kind.bits
    return value if kind.holds(value) else value - (1 << kind.bits)


def converted(value, text):
    """The constant ``value`` as the type that ``text`` names ([conv.integral], [conv.bool])."""
    kind = integer_type(text)
    if kind is None:
        raise _NotConstant
    if value is None:
        return None, kind
    if kind == BOOL:
        return int(bool(value)), BOOL
    if str(text).split() == ["char"] and not 0 <= value % 256 < 128:
        # Whether it has a sign depends on the host.
        return None, kind
    return wrapped(value, kind), kind


def literal(value, suffix="", is_decimal=True):
    """The constant that an integer literal with ``suffix`` stands for: the first type that holds it ([lex.icon])."""
    suffix = suffix.lower()
    kinds = [INT, UNSIGNED, LONG, SIZE]
    if "l" in suffix:
        kinds = [LONG, SIZE]
    if "u" in suffix:
        kinds = [kind for kind in kinds if not kind.is_signed]
    elif is_decimal:
        kinds = [kind for kind in kinds if kind.is_signed]
    for kind in kinds:
        if kind.holds(value):
            return value, kind
    raise _NotConstant


def promoted(kind):
    return INT if kind.bits < 32 else kind


def common_type(left, right):
    """The type of the usual arithmetic conversions ([expr.arith.conv])."""
    left, right = promoted(left), promoted(right)
    if left.bits == right.bits:
        return left if not left.is_signed else right
    return max(left, right, key=lambda kind: kind.bits)


def _require(*kinds):
    if None in kinds:
        raise _NotConstant


def _result(value, kind):
    if kind.is_signed and not kind.holds(value):
        # An overflow is no constant expression ([expr.const]).
        return None, kind
    return wrapped(value, kind), kind


def binary_result(op, left, right):
    """The constant ``left op right``."""
    (a, a_kind), (b, b_kind) = left, right
    if op in ("&&", "||"):
        if a is not None and bool(a) == (op == "||"):
            # The other operand is not evaluated.
            return int(bool(a)), BOOL
        if a is None or b is None:
            return None, BOOL
        return int(bool(a) and bool(b) if op == "&&" else bool(a) or bool(b)), BOOL
    _require(a_kind, b_kind)
    if op in ("<<", ">>"):
        kind = promoted(a_kind)
        if a is None or b is None or not 0 <= b < kind.bits:
            return None, kind
        if op == ">>":
            return a >> b, kind
        if kind.is_signed and (a < 0 or (a << b) >> kind.bits):
            return None, kind
        return wrapped(a << b, kind), kind
    kind = common_type(a_kind, b_kind)
    if a is None or b is None:
        return None, BOOL if op in _COMPARISONS else kind
    a, b = wrapped(a, kind), wrapped(b, kind)
    if op in _COMPARISONS:
        return int(_COMPARISONS[op](a, b)), BOOL
    if op not in ("/", "%"):
        return _result(_ARITHMETIC[op](a, b), kind)
    if b == 0:
        return None, kind
    quotient = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        quotient = -quotient
    # The remainder is not defined either where the quotient overflows ([expr.mul]p4).
    if _result(quotient, kind)[0] is None or op == "/":
        return _result(quotient, kind)
    return a - quotient * b, kind


def unary_result(op, operand):
    """The constant ``op operand``."""
    value, kind = operand
    if op == "!":
        return (None if value is None else int(not value)), BOOL
    _require(kind)
    kind = promoted(kind)
    if op == "+" or value is None:
        return value, kind
    return _result(-value if op == "-" else ~value, kind)
