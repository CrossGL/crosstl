"""CrossGL functions that compute with binary64 values in 64-bit integers.

Each value is the ``uint64_t`` with its bits. The functions round to nearest, ties to even, keep subnormal values and
signed zeros. Basic arithmetic quiets the first NaN while preserving its sign and payload. An invalid operation
without a NaN operand gives ``0x7FF8000000000000``. A conversion between formats keeps the sign and the leading bits of a
NaN. :mod:`.software_doubles` calls these functions where a target has no such type.

``cgl_double_round`` ends most of them: it takes a sign, a biased exponent and a significand whose leading bit is bit
62, with ten bits below the 53 that a ``double`` keeps. Bits that a shift drops are kept as a set lowest bit, since a
rounding needs to know only whether they were zero.
"""

from __future__ import annotations

import functools
import re

from .hub_types import type_from_name
from .rewrite import clone

__all__ = ["PREFIX", "arity", "closure", "helper_function", "lifted"]

PREFIX = "cgl_double_"

_SIGN = "0x8000000000000000ul"
_SIZE = "0x7FFFFFFFFFFFFFFFul"
_INFINITY = "0x7FF0000000000000ul"
_NAN = "0x7FF8000000000000ul"
_QUIET = "0x0008000000000000ul"
_FRACTION = "0x000FFFFFFFFFFFFFul"
_HIDDEN = "0x0010000000000000ul"
_ONE = "0x3FF0000000000000ul"

# name -> (result, parameters, body)
_SOURCES = {
    # The place of the highest set bit of a number that is not zero.
    "lead": (
        "int",
        "uint64_t x",
        "uint high = uint(x >> 32u);\n    return high != 0u ? int(findMSB(high)) + 32 : int(findMSB(uint(x)));",
    ),
    # A shift to the right that keeps lost bits as the lowest one.
    "jam": (
        "uint64_t",
        "uint64_t x, int count",
        """if (count <= 0) {
        return x;
    }
    if (count > 63) {
        return x != 0ul ? 1ul : 0ul;
    }
    return (x >> uint(count)) | ((x << uint(64 - count)) != 0ul ? 1ul : 0ul);""",
    ),
    "round": (
        "uint64_t",
        "uint64_t sign, int exponent, uint64_t significand",
        f"""int field = exponent - 1;
    uint64_t kept = significand;
    if (field >= 2046) {{
        return sign | {_INFINITY};
    }}
    if (field < 0) {{
        kept = {PREFIX}jam(significand, -field);
        field = 0;
    }}
    uint64_t rest = kept & 1023ul;
    kept = (kept + 512ul) >> 10u;
    if (rest == 512ul) {{
        kept = kept & ~1ul;
    }}
    return sign | ((uint64_t(field) << 52u) + kept);""",
    ),
    # The biased exponent and the significand, with its leading bit at bit 52, of a finite value that is not zero.
    "exponent": (
        "int",
        "uint64_t size",
        f"int field = int(size >> 52u);\n    return field != 0 ? field : {PREFIX}lead(size) - 51;",
    ),
    "significand": (
        "uint64_t",
        "uint64_t size",
        f"""if ((size >> 52u) != 0ul) {{
        return (size & {_FRACTION}) | {_HIDDEN};
    }}
    return size << uint(52 - {PREFIX}lead(size));""",
    ),
    # The high 64 bits of a product.
    "high": (
        "uint64_t",
        "uint64_t x, uint64_t y",
        """uint64_t x0 = x & 0xFFFFFFFFul;
    uint64_t x1 = x >> 32u;
    uint64_t y0 = y & 0xFFFFFFFFul;
    uint64_t y1 = y >> 32u;
    uint64_t first = x0 * y1 + ((x0 * y0) >> 32u);
    uint64_t second = x1 * y0 + (first & 0xFFFFFFFFul);
    return x1 * y1 + (first >> 32u) + (second >> 32u);""",
    ),
    "add": (
        "uint64_t",
        "uint64_t a, uint64_t b",
        f"""bool swapped = (b & {_SIZE}) > (a & {_SIZE});
    uint64_t x = swapped ? b : a;
    uint64_t y = swapped ? a : b;
    uint64_t large = x & {_SIZE};
    uint64_t small = y & {_SIZE};
    bool opposite = ((x ^ y) >> 63u) != 0ul;
    if (large >= {_INFINITY}) {{
        if (large > {_INFINITY}) {{
            return ((a & {_SIZE}) > {_INFINITY} ? a : b) | {_QUIET};
        }}
        return small == {_INFINITY} && opposite ? {_NAN} : x;
    }}
    if (small == 0ul) {{
        return large == 0ul ? x & y : x;
    }}
    int exponent = max(int(large >> 52u), 1);
    int other = max(int(small >> 52u), 1);
    uint64_t left = ((large & {_FRACTION}) | (large >= {_HIDDEN} ? {_HIDDEN} : 0ul)) << 9u;
    uint64_t right = ((small & {_FRACTION}) | (small >= {_HIDDEN} ? {_HIDDEN} : 0ul)) << 9u;
    right = {PREFIX}jam(right, exponent - other);
    uint64_t total = opposite ? left - right : left + right;
    if (total == 0ul) {{
        return 0ul;
    }}
    int lead = {PREFIX}lead(total);
    return {PREFIX}round(x & {_SIGN}, exponent + lead - 61, total << uint(62 - lead));""",
    ),
    "sub": (
        "uint64_t",
        "uint64_t a, uint64_t b",
        f"return {PREFIX}add(a, (b & {_SIZE}) > {_INFINITY} ? b : b ^ {_SIGN});",
    ),
    "mul": (
        "uint64_t",
        "uint64_t a, uint64_t b",
        f"""uint64_t x = a & {_SIZE};
    uint64_t y = b & {_SIZE};
    uint64_t sign = (a ^ b) & {_SIGN};
    if (x >= {_INFINITY} || y >= {_INFINITY}) {{
        if (x > {_INFINITY} || y > {_INFINITY}) {{
            return (x > {_INFINITY} ? a : b) | {_QUIET};
        }}
        return x == 0ul || y == 0ul ? {_NAN} : sign | {_INFINITY};
    }}
    if (x == 0ul || y == 0ul) {{
        return sign;
    }}
    uint64_t left = {PREFIX}significand(x) << 10u;
    uint64_t right = {PREFIX}significand(y) << 11u;
    uint64_t product = {PREFIX}high(left, right) | (left * right != 0ul ? 1ul : 0ul);
    int exponent = {PREFIX}exponent(x) + {PREFIX}exponent(y) - 1022;
    if ((product >> 62u) == 0ul) {{
        product = product << 1u;
        exponent = exponent - 1;
    }}
    return {PREFIX}round(sign, exponent, product);""",
    ),
    # One digit of 32 bits of the quotient of ``rest * 2^32`` and ``divisor``, whose highest bit is set.
    "digit": (
        "uint64_t",
        "uint64_t rest, uint64_t divisor",
        """uint64_t high = divisor >> 32u;
    uint64_t low = divisor & 0xFFFFFFFFul;
    uint64_t digit = rest / high;
    uint64_t left = rest - digit * high;
    for (int i = 0; i < 2; i++) {
        if (left <= 0xFFFFFFFFul && (digit > 0xFFFFFFFFul || digit * low > (left << 32u))) {
            digit = digit - 1ul;
            left = left + high;
        }
    }
    return digit;""",
    ),
    "div": (
        "uint64_t",
        "uint64_t a, uint64_t b",
        f"""uint64_t x = a & {_SIZE};
    uint64_t y = b & {_SIZE};
    uint64_t sign = (a ^ b) & {_SIGN};
    if (x >= {_INFINITY} || y >= {_INFINITY}) {{
        if (x > {_INFINITY} || y > {_INFINITY}) {{
            return (x > {_INFINITY} ? a : b) | {_QUIET};
        }}
        return x == y ? {_NAN} : (x == {_INFINITY} ? sign | {_INFINITY} : sign);
    }}
    if (y == 0ul) {{
        return x == 0ul ? {_NAN} : sign | {_INFINITY};
    }}
    if (x == 0ul) {{
        return sign;
    }}
    uint64_t rest = {PREFIX}significand(x) << 10u;
    uint64_t divisor = {PREFIX}significand(y) << 11u;
    uint64_t first = {PREFIX}digit(rest, divisor);
    rest = (rest << 32u) - first * divisor;
    uint64_t second = {PREFIX}digit(rest, divisor);
    rest = (rest << 32u) - second * divisor;
    uint64_t quotient = (first << 32u) + second;
    uint64_t lost = rest != 0ul ? 1ul : 0ul;
    int exponent = {PREFIX}exponent(x) - {PREFIX}exponent(y) + 1022;
    if ((quotient >> 63u) != 0ul) {{
        lost = lost | (quotient & 1ul);
        quotient = quotient >> 1u;
        exponent = exponent + 1;
    }}
    return {PREFIX}round(sign, exponent, quotient | lost);""",
    ),
    # One bit of the root in each step, from the highest one.
    "sqrt": (
        "uint64_t",
        "uint64_t a",
        f"""uint64_t x = a & {_SIZE};
    if (x == 0ul || a == {_INFINITY}) {{
        return a;
    }}
    if (x > {_INFINITY}) {{
        return a | {_QUIET};
    }}
    if (a >= {_SIGN}) {{
        return {_NAN};
    }}
    int exponent = {PREFIX}exponent(x) - 1023;
    uint64_t rest = {PREFIX}significand(x);
    if ((exponent & 1) != 0) {{
        rest = rest << 1u;
    }}
    uint64_t root = 0ul;
    uint64_t twice = 0ul;
    uint64_t place = 0x0020000000000000ul;
    rest = rest << 1u;
    while (place != 0ul) {{
        uint64_t next = twice + place;
        if (next <= rest) {{
            twice = next + place;
            rest = rest - next;
            root = root + place;
        }}
        rest = rest << 1u;
        place = place >> 1u;
    }}
    return {PREFIX}round(0ul, (exponent >> 1) + 1023, (root << 9u) | (rest != 0ul ? 1ul : 0ul));""",
    ),
    # ``a * b + c`` with one rounding. The product and ``c`` are numbers of 128 bits in two words.
    "fma": (
        "uint64_t",
        "uint64_t a, uint64_t b, uint64_t c",
        f"""uint64_t x = a & {_SIZE};
    uint64_t y = b & {_SIZE};
    uint64_t z = c & {_SIZE};
    if (x >= {_INFINITY} || y >= {_INFINITY} || z >= {_INFINITY} || x == 0ul || y == 0ul || z == 0ul) {{
        if (z == 0ul && x < {_INFINITY} && y < {_INFINITY} && x != 0ul && y != 0ul) {{
            return {PREFIX}mul(a, b);
        }}
        if (z > {_INFINITY} && x <= {_INFINITY} && y <= {_INFINITY}) {{
            return c | {_QUIET};
        }}
        if (z == {_INFINITY} && x < {_INFINITY} && y < {_INFINITY}) {{
            return c;
        }}
        return {PREFIX}add({PREFIX}mul(a, b), c);
    }}
    uint64_t sign = (a ^ b) & {_SIGN};
    bool opposite = ((sign ^ c) >> 63u) != 0ul;
    uint64_t left = {PREFIX}significand(x) << 9u;
    uint64_t right = {PREFIX}significand(y) << 10u;
    uint64_t high = {PREFIX}high(left, right);
    uint64_t low = left * right;
    int exponent = {PREFIX}exponent(x) + {PREFIX}exponent(y) - 1023;
    uint64_t added = {PREFIX}significand(z) << 7u;
    uint64_t rest = 0ul;
    int distance = exponent - {PREFIX}exponent(z);
    if (distance < 0) {{
        int count = -distance;
        exponent = exponent - distance;
        if (count > 63) {{
            low = {PREFIX}jam(high, count - 64) | (low != 0ul ? 1ul : 0ul);
            high = 0ul;
        }} else {{
            low = {PREFIX}jam(low, count) | (high << uint(64 - count));
            high = high >> uint(count);
        }}
    }} else if (distance > 63) {{
        rest = {PREFIX}jam(added, distance - 64);
        added = 0ul;
    }} else if (distance > 0) {{
        rest = added << uint(64 - distance);
        added = added >> uint(distance);
    }}
    if (opposite) {{
        if (high < added || (high == added && low < rest)) {{
            sign = sign ^ {_SIGN};
            uint64_t kept = high;
            high = added;
            added = kept;
            kept = low;
            low = rest;
            rest = kept;
        }}
        high = high - added - (low < rest ? 1ul : 0ul);
        low = low - rest;
        if ((high | low) == 0ul) {{
            return 0ul;
        }}
    }} else {{
        low = low + rest;
        high = high + added + (low < rest ? 1ul : 0ul);
    }}
    if (high == 0ul) {{
        high = low;
        low = 0ul;
        exponent = exponent - 64;
        if ((high >> 63u) != 0ul) {{
            low = high << 63u;
            high = high >> 1u;
            exponent = exponent + 1;
        }}
    }}
    int up = 62 - {PREFIX}lead(high);
    if (up > 0) {{
        high = (high << uint(up)) | (low >> uint(64 - up));
        low = low << uint(up);
    }}
    return {PREFIX}round(sign, exponent + 3 - up, high | (low != 0ul ? 1ul : 0ul));""",
    ),
    # The remainder of ``a / b`` with the sign of ``a``, as C's ``fmod``. It is exact.
    "fmod": (
        "uint64_t",
        "uint64_t a, uint64_t b",
        f"""uint64_t x = a & {_SIZE};
    uint64_t y = b & {_SIZE};
    if (x > {_INFINITY} || y > {_INFINITY}) {{
        return (x > {_INFINITY} ? a : b) | {_QUIET};
    }}
    if (x == {_INFINITY} || y == 0ul) {{
        return {_NAN};
    }}
    if (x < y || x == 0ul) {{
        return a;
    }}
    int exponent = {PREFIX}exponent(y);
    int count = {PREFIX}exponent(x) - exponent;
    uint64_t divisor = {PREFIX}significand(y);
    uint64_t rest = {PREFIX}significand(x) % divisor;
    while (count > 0) {{
        int bits = min(count, 11);
        rest = (rest << uint(bits)) % divisor;
        count = count - bits;
    }}
    if (rest == 0ul) {{
        return a & {_SIGN};
    }}
    int lead = {PREFIX}lead(rest);
    return {PREFIX}round(a & {_SIGN}, exponent + lead - 52, rest << uint(62 - lead));""",
    ),
    "neg": ("uint64_t", "uint64_t a", f"return a ^ {_SIGN};"),
    # ``x++`` and ``x--``, whose value is the one before.
    "step": (
        "uint64_t",
        "inout uint64_t place, uint64_t size",
        "uint64_t old = place;\n    place = cgl_double_add(old, size);\n    return old;",
    ),
    "abs": ("uint64_t", "uint64_t a", f"return a & {_SIZE};"),
    "cuda_abs": (
        "uint64_t",
        "uint64_t a",
        f"return (a & {_SIZE}) > {_INFINITY} ? a : a & {_SIZE};",
    ),
    "truth": ("bool", "uint64_t a", "return (a << 1u) != 0ul;"),
    "eq": (
        "bool",
        "uint64_t a, uint64_t b",
        f"return (a == b && (a & {_SIZE}) <= {_INFINITY}) || ((a | b) << 1u) == 0ul;",
    ),
    "lt": (
        "bool",
        "uint64_t a, uint64_t b",
        f"""if ((a & {_SIZE}) > {_INFINITY} || (b & {_SIZE}) > {_INFINITY} || ((a | b) << 1u) == 0ul) {{
        return false;
    }}
    if (((a ^ b) >> 63u) != 0ul) {{
        return a > b;
    }}
    return a < {_SIGN} ? a < b : b < a;""",
    ),
    "le": (
        "bool",
        "uint64_t a, uint64_t b",
        f"return {PREFIX}lt(a, b) || {PREFIX}eq(a, b);",
    ),
    "isnan": ("bool", "uint64_t a", f"return (a & {_SIZE}) > {_INFINITY};"),
    "isinf": ("bool", "uint64_t a", f"return (a & {_SIZE}) == {_INFINITY};"),
    "copysign": (
        "uint64_t",
        "uint64_t a, uint64_t b",
        f"return (a & {_SIZE}) | (b & {_SIGN});",
    ),
    "pick": ("uint64_t", "uint64_t a, uint64_t b, bool c", "return c ? b : a;"),
    "words": ("uvec2", "uint64_t a", "return uvec2(uint(a), uint(a >> 32u));"),
    "from_words": (
        "uint64_t",
        "uvec2 words",
        "return (uint64_t(words.y) << 32u) | uint64_t(words.x);",
    ),
    # A NaN gives way to a number. For two NaNs, match the quiet second
    # payload in metal_double_minmax. Order negative zero below positive zero.
    "min": (
        "uint64_t",
        "uint64_t a, uint64_t b",
        f"""if (((a | b) << 1u) == 0ul) {{
        return a | b;
    }}
    if ((a & {_SIZE}) > {_INFINITY}) {{
        return (b & {_SIZE}) > {_INFINITY} ? b | {_QUIET} : b;
    }}
    return {PREFIX}lt(b, a) ? b : a;""",
    ),
    "max": (
        "uint64_t",
        "uint64_t a, uint64_t b",
        f"""if (((a | b) << 1u) == 0ul) {{
        return a & b;
    }}
    if ((a & {_SIZE}) > {_INFINITY}) {{
        return (b & {_SIZE}) > {_INFINITY} ? b | {_QUIET} : b;
    }}
    return {PREFIX}lt(a, b) ? b : a;""",
    ),
    "sign": (
        "uint64_t",
        "uint64_t a",
        f"return (a << 1u) == 0ul || (a & {_SIZE}) > {_INFINITY} ? a : (a & {_SIGN}) | {_ONE};",
    ),
    "trunc": (
        "uint64_t",
        "uint64_t a",
        f"""int field = int((a >> 52u) & 2047ul);
    if (field < 1023) {{
        return a & {_SIGN};
    }}
    if (field > 1074) {{
        return (a & {_SIZE}) > {_INFINITY} ? a | {_QUIET} : a;
    }}
    return a & ~(({_HIDDEN} >> uint(field - 1023)) - 1ul);""",
    ),
    "floor": (
        "uint64_t",
        "uint64_t a",
        f"""uint64_t whole = {PREFIX}trunc(a);
    return a > {_SIGN} && whole != a ? {PREFIX}add(whole, {_SIGN} | {_ONE}) : whole;""",
    ),
    "ceil": (
        "uint64_t",
        "uint64_t a",
        f"return {PREFIX}floor(a ^ {_SIGN}) ^ {_SIGN};",
    ),
    # To the nearest integer, ties to even: adding 2^52 leaves no bits of the fraction.
    "rint": (
        "uint64_t",
        "uint64_t a",
        f"""uint64_t x = a & {_SIZE};
    if (x >= 0x4330000000000000ul) {{
        return x > {_INFINITY} ? a | {_QUIET} : a;
    }}
    return (a & {_SIGN}) | {PREFIX}add({PREFIX}add(x, 0x4330000000000000ul), 0xC330000000000000ul);""",
    ),
    "from_float": (
        "uint64_t",
        "float x",
        f"""uint bits = floatBitsToUint(x);
    uint64_t sign = uint64_t(bits >> 31u) << 63u;
    uint size = bits & 0x7FFFFFFFu;
    if (size >= 0x7F800000u) {{
        uint64_t rest = uint64_t(size) << 29u;
        return sign | {_INFINITY} | (size > 0x7F800000u ? {_NAN} | rest : 0ul);
    }}
    if (size >= 0x00800000u) {{
        return sign | ((uint64_t(size) << 29u) + 0x3800000000000000ul);
    }}
    if (size == 0u) {{
        return sign;
    }}
    int lead = int(findMSB(size));
    return sign | ((uint64_t(size) << uint(52 - lead)) + (uint64_t(lead + 873) << 52u));""",
    ),
    # The bits of the nearest number with ``fraction`` bits after the leading one and the exponent bias ``bias``.
    "narrow": (
        "uint",
        "uint64_t a, int fraction, int bias",
        f"""uint64_t x = a & {_SIZE};
    uint infinity = uint(2 * bias + 1) << uint(fraction);
    if (x >= {_INFINITY}) {{
        uint rest = uint((x & {_FRACTION}) >> uint(52 - fraction));
        return x > {_INFINITY} ? infinity | (1u << uint(fraction - 1)) | rest : infinity;
    }}
    if (x < {_HIDDEN}) {{
        return 0u;
    }}
    int field = int(x >> 52u) - 1024 + bias;
    if (field >= 2 * bias) {{
        return infinity;
    }}
    int drop = 52 - fraction;
    uint64_t kept = ((x & {_FRACTION}) | {_HIDDEN}) << 1u;
    if (field < 0) {{
        kept = {PREFIX}jam(kept, -field);
        field = 0;
    }}
    uint64_t half = 1ul << uint(drop);
    uint64_t rest = kept & ((half << 1u) - 1ul);
    uint rounded = uint(kept >> uint(drop + 1));
    if (rest > half || (rest == half && (rounded & 1u) != 0u)) {{
        rounded = rounded + 1u;
    }}
    return (uint(field) << uint(fraction)) + rounded;""",
    ),
    "to_float": (
        "float",
        "uint64_t a",
        f"return uintBitsToFloat((uint(a >> 63u) << 31u) | {PREFIX}narrow(a, 23, 127));",
    ),
    "to_half": (
        "float",
        "uint64_t a",
        f"return unpackHalf2x16((uint(a >> 63u) << 15u) | {PREFIX}narrow(a, 10, 15)).x;",
    ),
    "from_uint": (
        "uint64_t",
        "uint x",
        """if (x == 0u) {
        return 0ul;
    }
    int lead = int(findMSB(x));
    return (uint64_t(x) << uint(52 - lead)) + (uint64_t(lead + 1022) << 52u);""",
    ),
    "from_int": (
        "uint64_t",
        "int x",
        f"return x < 0 ? {_SIGN} | {PREFIX}from_uint(0u - uint(x)) : {PREFIX}from_uint(uint(x));",
    ),
    "from_ulong": (
        "uint64_t",
        "uint64_t x",
        f"""if (x == 0ul) {{
        return 0ul;
    }}
    int lead = {PREFIX}lead(x);
    uint64_t significand = lead > 62 ? (x >> 1u) | (x & 1ul) : x << uint(62 - lead);
    return {PREFIX}round(0ul, lead + 1023, significand);""",
    ),
    "from_long": (
        "uint64_t",
        "int64_t x",
        f"""uint64_t bits = uint64_t(x);
    return bits >= {_SIGN} ? {_SIGN} | {PREFIX}from_ulong(~bits + 1ul) : {PREFIX}from_ulong(bits);""",
    ),
    # Toward zero. A number past the range gives its end, and a NaN 0.
    "whole": (
        "uint64_t",
        "uint64_t a, uint64_t limit",
        f"""uint64_t x = a & {_SIZE};
    int field = int(x >> 52u);
    if (field < 1023 || x > {_INFINITY}) {{
        return 0ul;
    }}
    if (field > 1086) {{
        return limit;
    }}
    uint64_t significand = (x & {_FRACTION}) | {_HIDDEN};
    uint64_t value = field < 1075 ? significand >> uint(1075 - field) : significand << uint(field - 1075);
    return value > limit ? limit : value;""",
    ),
    "to_uint": (
        "uint",
        "uint64_t a",
        f"return a >= {_SIGN} ? 0u : uint({PREFIX}whole(a, 0xFFFFFFFFul));",
    ),
    "to_int": (
        "int",
        "uint64_t a",
        f"""bool negative = a >= {_SIGN};
    uint value = uint({PREFIX}whole(a, negative ? 0x80000000ul : 0x7FFFFFFFul));
    return int(negative ? 0u - value : value);""",
    ),
    "to_ulong": (
        "uint64_t",
        "uint64_t a",
        f"return a >= {_SIGN} ? 0ul : {PREFIX}whole(a, 0xFFFFFFFFFFFFFFFFul);",
    ),
    "to_long": (
        "int64_t",
        "uint64_t a",
        f"""bool negative = a >= {_SIGN};
    uint64_t value = {PREFIX}whole(a, negative ? {_SIGN} : {_SIZE});
    return int64_t(negative ? ~value + 1ul : value);""",
    ),
}

_LANES = "xyzw"


def lifted(name, lanes):
    """The name of the form of the helper ``name`` that takes and gives vectors of ``lanes`` components."""
    return f"{PREFIX}{name}" if lanes == 1 else f"{PREFIX}{name}_{lanes}"


def arity(name) -> int:
    """How many operands the helper ``name`` takes."""
    return _SOURCES[name][1].count(",") + 1


def _vector(name, lanes):
    scalar = type_from_name(name)
    prefix = {"b": "bvec", "f": "vec"}.get(scalar.kind)
    if prefix is None:
        prefix = scalar.kind + ("64vec" if scalar.bits == 64 else "vec")
    return f"{prefix}{lanes}"


def _source(name, lanes):
    result, parameters, body = _SOURCES[name]
    if name == "step" and lanes > 1:
        vector = _vector(result, lanes)
        body = body.replace("add(", f"add_{lanes}(").replace(result, vector)
        parameters = parameters.replace(result, vector)
        return f"{vector} {lifted(name, lanes)}({parameters}) {{\n    {body}\n}}"
    if lanes == 1:
        return f"{result} {PREFIX}{name}({parameters}) {{\n    {body}\n}}"
    typed = [parameter.split() for parameter in parameters.split(", ")]
    declared = ", ".join(f"{_vector(kind, lanes)} {item}" for kind, item in typed)
    calls = ", ".join(
        f"{PREFIX}{name}({', '.join(f'{item}.{lane}' for _kind, item in typed)})"
        for lane in _LANES[:lanes]
    )
    vector = _vector(result, lanes)
    return f"{vector} {lifted(name, lanes)}({declared}) {{\n    return {vector}({calls});\n}}"


@functools.lru_cache(maxsize=None)
def _parsed(key):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    text = "shader __cgl_double_helpers {\n" + _source(*key) + "\n}\n"
    (function,) = SOURCE_REGISTRY.get("cgl").parse(text).functions
    return function


def helper_function(key):
    """A fresh copy of the function of ``key``, a helper's name and its number of lanes."""
    return clone(_parsed(key))


@functools.lru_cache(maxsize=None)
def _called(name):
    text = _SOURCES[name][2]
    return [other for other in _SOURCES if re.search(rf"\b{PREFIX}{other}\(", text)]


def closure(keys):
    """``keys`` and every helper they call, each after the ones it calls."""
    ordered: list[tuple[str, int]] = []

    def add(key):
        if key in ordered:
            return
        name, lanes = key
        if name == "step":
            add(("add", lanes))
        else:
            for other in [name] if lanes > 1 else _called(name):
                add((other, 1))
        ordered.append(key)

    for key in sorted(keys):
        add(key)
    return ordered
