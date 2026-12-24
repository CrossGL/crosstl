"""CUDA's SIMD intrinsics on integers packed into a word: ``__vsubss4`` and the other ``__v...2`` and ``__v...4``.

Each one splits its 32-bit operands into two halfwords or four bytes, works on each part and returns a word (CUDA Math
API, "SIMD Intrinsics"). No other language has them, HIP included, so :mod:`.library_functions` adds the definition of each
one that a program calls.

An operation without a sign in its name wraps around. ``ss`` and ``us`` saturate a signed and an unsigned result. The
signed rounded average rounds a half away from zero for a negative sum and up otherwise, as nvcc's code for it does.
"""

from __future__ import annotations

import re

__all__ = ["packed_integer_definition"]

_SIGNED_SUM = "(x + y + (x + y >= 0 ? 1 : 0)) >> 1"
# Name without the leading ``__v`` and the number of parts -> whether the parts are signed, and the value of a part.
_BINARY = {
    "add": (False, "x + y"),
    "addss": (True, "min(max(x + y, -{half}), {half} - 1)"),
    "addus": (False, "min(x + y, {mask})"),
    "sub": (False, "x - y"),
    "subss": (True, "min(max(x - y, -{half}), {half} - 1)"),
    "subus": (False, "max(x - y, 0)"),
    "avgs": (True, _SIGNED_SUM),
    "avgu": (False, "(x + y + 1) >> 1"),
    "haddu": (False, "(x + y) >> 1"),
    "absdiffs": (True, "abs(x - y)"),
    "absdiffu": (False, "abs(x - y)"),
    "maxs": (True, "max(x, y)"),
    "maxu": (False, "max(x, y)"),
    "mins": (True, "min(x, y)"),
    "minu": (False, "min(x, y)"),
}
_UNARY = {
    "abs": (True, "abs(x)"),
    "absss": (True, "min(abs(x), {half} - 1)"),
    "neg": (True, "-x"),
    "negss": (True, "min(-x, {half} - 1)"),
}
_ORDER = {"ge": ">=", "gt": ">", "le": "<=", "lt": "<"}
for _prefix, _true in (("cmp", "{mask}"), ("set", "1")):
    for _name, _operator in (("eq", "=="), ("ne", "!=")):
        _BINARY[_prefix + _name] = (False, f"x {_operator} y ? {_true} : 0")
    for _name, _operator in _ORDER.items():
        for _sign in "su":
            _BINARY[_prefix + _name + _sign] = (
                _sign == "s",
                f"x {_operator} y ? {_true} : 0",
            )
# The sums of the differences of all parts.
_SUMS = {"sads": (True, "abs(x - y)"), "sadu": (False, "abs(x - y)")}
_NAME = re.compile(
    rf"__v({'|'.join(sorted([*_BINARY, *_UNARY, *_SUMS], key=len, reverse=True))})([24])"
)

_PART = {
    True: "(int)({word} << ({top} - at)) >> {top}",
    False: "(int)(({word} >> at) & {mask}u)",
}
_FUNCTION = """
static __device__ unsigned int {name}({parameters}) {{
  unsigned int result = 0u;
  for (int at = 0; at < 32; at += {width}) {{
{parts}    result {update};
  }}
  return result;
}}
"""


def packed_integer_definition(name):
    """The CUDA source of the SIMD intrinsic ``name``, or ``None`` for any other function."""
    if _NAME.fullmatch(name) is None:
        return None
    return _definition(name)


def _definition(name):
    operation, parts = _NAME.fullmatch(name).groups()
    width = 32 // int(parts)
    values = {"half": 1 << (width - 1), "mask": (1 << width) - 1, "top": 32 - width}
    signed, value = _BINARY.get(operation) or _UNARY.get(operation) or _SUMS[operation]
    value = value.format(**values)
    words = ("a",) if operation in _UNARY else ("a", "b")
    return _FUNCTION.format(
        name=name,
        width=width,
        parameters=", ".join(f"unsigned int {word}" for word in words),
        parts="".join(
            f"    int {part} = {_PART[signed].format(word=word, **values)};\n"
            for part, word in zip("xy", words)
        ),
        update=(
            f"+= (unsigned int)({value})"
            if operation in _SUMS
            else f"|= ((unsigned int)({value}) & {values['mask']}u) << at"
        ),
    )
