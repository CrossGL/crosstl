"""Preserve the rounded product of two binary64 words on Metal."""

# Use the same exact 53 by 53 bit product for scaled integer indices and
# binary64 stores. Each high limb has 21 bits. The two cross products and
# the carry from the bottom limb fit in 54 bits.
SIGNIFICAND_PRODUCT = """
    uint64_t lo_x = uint64_t(uint(x));
    uint64_t lo_y = uint64_t(uint(y));
    uint64_t hi_x = x >> 32u;
    uint64_t hi_y = y >> 32u;
    uint64_t bottom = lo_x * lo_y;
    uint64_t middle = hi_x * lo_y + hi_y * lo_x + (bottom >> 32u);
    uint64_t low = (middle << 32u) | uint64_t(uint(bottom));
    uint64_t high = hi_x * hi_y + (middle >> 32u);
"""

# For a positive biased exponent, drop "distance" bits including a
# sticky low bit. A subnormal drops more before the same nearest-even
# rounding. Adding the rounded significand packs its implicit bit and
# carries into the exponent, including on overflow.
ROUND_SIGNIFICAND = """
    if (power < 1) {
        distance += uint(1 - power);
        power = 1;
    }
    uint64_t half_ulp = uint64_t(1u) << (distance - 1u);
    uint64_t bias = (half_ulp - 1u) + ((bits >> distance) & 1u);
    uint64_t rounded = (bits + bias) >> distance;
    uint64_t magnitude = (uint64_t(power - 1) << 52u) + rounded;
    return sign | magnitude;
"""


# Use a biased exponent throughout. A product with exponent below -53
# cannot reach half the least subnormal, even with a normalization carry.
# This also excludes two subnormal inputs before the bit search.
#
# Once normalized the leading bit is at position 104 or 105. Retain the
# high 58 bits of the product, folding any discarded tail into a sticky
# bit. Removing 4 or 5 bits gives the normal significand. Removing up to
# 53 more for a subnormal gives a single rounding with no wide shifts.
PRODUCT = (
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
    if (ax == infinity || bx == infinity) {
        if (ax == 0u || bx == 0u) return infinity | (implicit >> 1u);
        return sign | infinity;
    }
    if (ax == 0u || bx == 0u) return sign;

    int power = int(ax >> 52u) + int(bx >> 52u) - 1023;
    if (power < -53) return sign;
    uint64_t mask = implicit - 1u;
    uint64_t x = (ax & mask) | implicit;
    uint64_t y = (bx & mask) | implicit;
    if (ax < implicit || bx < implicit) {
        uint64_t sub = ax < implicit ? ax : bx;
        uint top = uint(sub >> 32u);
        uint lead = top == 0u ? uint(findMSB(uint(sub))) : 32u + uint(findMSB(top));
        uint shift = 52u - lead;
        if (ax < implicit) x = sub << shift;
        else y = sub << shift;
        power = power + 1 - int(shift);
    }
"""
    + SIGNIFICAND_PRODUCT
    + """
    uint extra = uint(high >> 41u);
    power += int(extra);
    if (power >= 2047) return sign | infinity;
    if (power < -52) return sign;

    uint64_t bits = (high << 16u) | (low >> 48u);
    if ((low << 16u) != 0u) bits |= 1u;
    uint distance = 4u + extra;
"""
    + ROUND_SIGNIFICAND
    + "}\n"
)
