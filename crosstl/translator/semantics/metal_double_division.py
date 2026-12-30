"""Divide two binary64 words with four base-8192 quotient digits."""

from .metal_double_multiplication import ROUND_SIGNIFICAND


def _operand(value, name):
    """Normalize even the least subnormal before taking the exponent difference."""
    return f"""
    int {name}_exp = int({value} >> 52u);
    uint64_t {name} = {value} & mask;
    if ({name}_exp == 0) {{
        uint top = uint({name} >> 32u);
        uint lead = top == 0u ? uint(findMSB(uint({name}))) : 32u + uint(findMSB(top));
        uint shift = 52u - lead;
        {name} = {name} << shift;
        {name}_exp = 1 - int(shift);
    }} else {{
        {name} |= implicit;
    }}
"""


# With 0 <= r < y and 2**52 <= y < 2**53, the next digit is
# floor(r * 2**13 / y). Dropping 38 divisor bits and 25 numerator bits
# gives a 28 by 15 bit integer division. Truncating the divisor inflates
# the ratio by less than 2**13 / 2**14, so the digit is exact or one high.
# The unsigned subtraction retains the exact difference modulo 2**64.
# Its magnitude is less than y, so the top bit identifies an overestimate.
QUOTIENT = (
    """
uint64_t NAME(uint64_t a, uint64_t b) {
    uint64_t sign_bit = uint64_t(1u) << 63u;
    uint64_t sign = (a ^ b) & sign_bit;
    uint64_t implicit = uint64_t(1u) << 52u;
    uint64_t infinity = uint64_t(0x7ff00000u) << 32u;
    uint64_t ax = a & ~sign_bit;
    uint64_t bx = b & ~sign_bit;
    if (ax > infinity) return a | (implicit >> 1u);
    if (bx > infinity) return b | (implicit >> 1u);
    if (ax == infinity || bx == 0u) {
        if (ax == bx) return infinity | (implicit >> 1u);
        return sign | infinity;
    }
    if (ax == 0u || bx == infinity) return sign;

    uint64_t mask = implicit - 1u;
"""
    + _operand("ax", "x")
    + _operand("bx", "y")
    + """
    int power = x_exp - y_exp + 1023;
    if (x < y) {
        x = x << 1u;
        power -= 1;
    }
    if (power >= 2047) return sign | infinity;
    if (power < -52) return sign;

    uint64_t quotient = uint64_t(1u);
    uint64_t r = x - y;
    uint divisor = uint(y >> 38u);
    for (uint i = 0u; i < 4u; i += 1u) {
        uint digit = uint(r >> 25u) / divisor;
        r = (r << 13u) - uint64_t(digit) * y;
        if ((r >> 63u) != 0u) {
            digit -= 1u;
            r += y;
        }
        quotient = (quotient << 13u) | uint64_t(digit);
    }

    uint64_t bits = quotient << 2u;
    r = r << 1u;
    if (r >= y) {
        bits |= 2u;
        r -= y;
    }
    if (r != 0u) bits |= 1u;
    uint distance = 2u;
"""
    + ROUND_SIGNIFICAND
    + "}\n"
)
