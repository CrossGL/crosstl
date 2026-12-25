"""Types of Metal integer literals and C-style scalar casts in call arguments.

Template argument deduction types each call argument. An integer literal has the
first type of its row in C++14 [lex.icon] Table 6 that represents its value. MSL
makes ``int`` 32 bits and ``long`` 64 bits wide (MSL 4.0 section 2.1, Table
2.1), so ``1L`` is ``long``, ``0x80000000`` is ``uint``, ``3000000000`` is
``long`` and ``4294967296u`` is ``ulong``. A literal that needs ``long long``,
or one with an ``ll`` suffix, stays untyped.

The C-style cast ``(T)e`` has type ``T`` ([expr.cast]/1). It is typed only when
``T`` is one Metal built-in scalar spelling, which no variable can be named, so
``(T)`` cannot be a parenthesized expression, and when ``e`` is one complete
operand: a literal, a name with member and subscript accesses, or a balanced
parenthesized group. A cast followed by a binary tail, such as
``(int)a - (int)b``, is left for the binary-operator rule, which types each side.
"""

from __future__ import annotations

import re

_INT_MAX = 2**31 - 1
_UINT_MAX = 2**32 - 1
_LONG_MAX = 2**63 - 1
_ULONG_MAX = 2**64 - 1

_INTEGER_LITERAL = re.compile(
    r"(?P<digits>0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*)"
    r"(?P<suffix>(?:[uU][lL]?|[lL][uU]?)?)"
)
# Candidate types per [lex.icon] Table 6, for a decimal or an octal/hex literal.
_DECIMAL_TYPES = {
    "": (("int", _INT_MAX), ("long", _LONG_MAX)),
    "u": (("uint", _UINT_MAX), ("ulong", _ULONG_MAX)),
    "l": (("long", _LONG_MAX),),
    "ul": (("ulong", _ULONG_MAX),),
}
_BASED_TYPES = {
    "": (
        ("int", _INT_MAX),
        ("uint", _UINT_MAX),
        ("long", _LONG_MAX),
        ("ulong", _ULONG_MAX),
    ),
    "u": (("uint", _UINT_MAX), ("ulong", _ULONG_MAX)),
    "l": (("long", _LONG_MAX), ("ulong", _ULONG_MAX)),
    "ul": (("ulong", _ULONG_MAX),),
}
# Built-in scalar spellings a C-style cast may name; each is a keyword or a library typedef, never a variable.
_CAST_SCALARS = frozenset(
    {
        "bool",
        "char",
        "uchar",
        "short",
        "ushort",
        "int",
        "uint",
        "long",
        "ulong",
        "half",
        "float",
        "bfloat",
        "int8_t",
        "uint8_t",
        "int16_t",
        "uint16_t",
        "int32_t",
        "uint32_t",
        "int64_t",
        "uint64_t",
        "size_t",
    }
)
_CAST_HEAD = re.compile(r"\(\s*(?:metal\s*::\s*)?(?P<type>[A-Za-z_]\w*)\s*\)")
_NAME = re.compile(r"[A-Za-z_]\w*")
_MEMBER = re.compile(r"\s*\.\s*[A-Za-z_]\w*")
_NUMBER = re.compile(r"[0-9][0-9A-Za-z_.]*")


def integer_literal_type(text: str) -> str | None:
    """The type of the integer literal ``text``, or None when it is no integer literal MSL types."""
    match = _INTEGER_LITERAL.fullmatch(text)
    if match is None:
        return None
    digits = match.group("digits")
    if digits[:2] in {"0x", "0X"}:
        value, table = int(digits[2:], 16), _BASED_TYPES
    elif len(digits) > 1 and digits[0] == "0":
        value, table = int(digits, 8), _BASED_TYPES
    else:
        value, table = int(digits), _DECIMAL_TYPES
    suffix = "".join(sorted(match.group("suffix").lower(), reverse=True))
    for type_name, maximum in table[suffix]:
        if value <= maximum:
            return type_name
    return None


def c_style_scalar_cast_type(preprocessor, text: str) -> str | None:
    """``T`` for a whole-expression cast ``(T)e`` to a built-in scalar or a vector of one, or None."""
    head = _CAST_HEAD.match(text)
    if head is None:
        return None
    type_name = head.group("type")
    if type_name not in _CAST_SCALARS and not (
        type_name[-1] in "234" and type_name[:-1] in _CAST_SCALARS
    ):
        return None
    operand = text[head.end() :].strip()
    if not operand or not _is_complete_operand(preprocessor, operand):
        return None
    return head.group("type")


def _is_complete_operand(preprocessor, operand: str) -> bool:
    if operand[0] == "(":
        close = preprocessor._find_matching_delimiter(operand, 0, "(", ")")
        return close == len(operand) - 1
    if _NUMBER.fullmatch(operand):
        return True
    name = _NAME.match(operand)
    if name is None:
        return False
    position = name.end()
    while position < len(operand):
        member = _MEMBER.match(operand, position)
        if member is not None:
            position = member.end()
            continue
        while position < len(operand) and operand[position].isspace():
            position += 1
        if position >= len(operand) or operand[position] != "[":
            return False
        close = preprocessor._find_matching_delimiter(operand, position, "[", "]")
        if close is None:
            return False
        position = close + 1
    return True
