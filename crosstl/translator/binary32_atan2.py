"""Finite ratio reduction and special values shared by binary32 atan2 and atan2pi."""


def reduced_ratio(*, precise="", inv_pi=False):
    """Handle exceptional arguments and reduce nonzero finite inputs to a ratio in [0, 1].

    An exponent difference over 24 makes atan(r) equal to r at binary32 precision.
    For atan2pi, divide the significand ratio by pi *before* rounding a tiny result
    to subnormal precision. Otherwise the division itself can flush to zero.
    """
    if inv_pi:
        full, half = "0x3f800000u", "0x3f000000u"
        quarter, three_quarters = "0x3e800000u", "0x3f400000u"
        tiny = "fraction * 0.31830987334251404 + fraction * 1.2841276e-08"
    else:
        full, half = "0x40490fdbu", "0x3fc90fdbu"
        quarter, three_quarters = "0x3f490fdbu", "0x4016cbe4u"
        tiny = "fraction"
    return f"""    uint yBits = asuint(y);
    uint xBits = asuint(x);
    uint yMagnitude = yBits & 0x7fffffffu;
    uint xMagnitude = xBits & 0x7fffffffu;
    uint sign = yBits & 0x80000000u;
    bool negativeX = (xBits & 0x80000000u) != 0u;
    if (yMagnitude > 0x7f800000u || xMagnitude > 0x7f800000u) {{
        return asfloat(0x7fc00000u);
    }}
    // Numeric comparisons do not distinguish signed zeros.
    if (yMagnitude == 0u) {{
        return asfloat(sign | (negativeX ? {full} : 0u));
    }}
    if (xMagnitude == 0u) {{ return asfloat(sign | {half}); }}
    if (yMagnitude == 0x7f800000u) {{
        uint angle = xMagnitude == 0x7f800000u
            ? (negativeX ? {three_quarters} : {quarter}) : {half};
        return asfloat(sign | angle);
    }}
    if (xMagnitude == 0x7f800000u) {{
        return asfloat(sign | (negativeX ? {full} : 0u));
    }}
    bool invert = yMagnitude > xMagnitude;
    uint smaller = invert ? xMagnitude : yMagnitude;
    uint larger = invert ? yMagnitude : xMagnitude;
    uint smallExponent = smaller >> 23u;
    uint largeExponent = larger >> 23u;
    uint smallSignificand = (smaller & 0x007fffffu)
        | (smallExponent == 0u ? 0u : 0x00800000u);
    uint largeSignificand = (larger & 0x007fffffu)
        | (largeExponent == 0u ? 0u : 0x00800000u);
    uint difference = (largeExponent == 0u ? 1u : largeExponent)
        - (smallExponent == 0u ? 1u : smallExponent);
    {precise}float fraction = float(smallSignificand) / float(largeSignificand);
    // Scale significands instead of dividing subnormal or overflowing operands.
    if (difference > 24u) {{
        if (invert) {{ return asfloat(sign | {half}); }}
        if (negativeX) {{ return asfloat(sign | {full}); }}
        uint fractionBits = asuint({tiny});
        int exponent = int(fractionBits >> 23u) - int(difference);
        uint result = 0u;
        if (exponent > 0) {{
            result = fractionBits - (difference << 23u);
        }} else if (exponent >= -23) {{
            // Round a subnormal result to nearest-even without float flushing.
            uint shift = uint(1 - exponent);
            uint significand = (fractionBits & 0x007fffffu) | 0x00800000u;
            result = significand >> shift;
            uint remainder = significand & ((1u << shift) - 1u);
            uint halfway = 1u << (shift - 1u);
            if (remainder > halfway || (remainder == halfway && (result & 1u) != 0u)) {{
                result += 1u;
            }}
        }}
        return asfloat(result | sign);
    }}
    {precise}float reduced = fraction * asfloat((127u - difference) << 23u);"""


def binary32_atan2(name: str, *, hlsl: bool = False) -> str:
    """Spell the helper shared by direct HLSL output and portable lowering.

    A function attribute keeps the arithmetic precise through CrossGL. HLSL
    puts the qualifier on the local values that feed the result instead.

    For 0 <= r <= 1, interpolate (atan(r) - r) / r**3 in z = r**2 at the
    nine shifted Chebyshev roots z[k] = (1 + cos((2*k+1)*pi/18)) / 2.
    The coefficients below are the power basis rounded to binary32.
    Keeping the leading r separate makes tiny results accurate and avoids
    cancellation near the former pi/4 range-reduction boundary.
    """
    attribute = "" if hlsl else "@precise\n"
    precise = "precise " if hlsl else ""
    return f"""{attribute}float {name}(float y, float x) {{
{reduced_ratio(precise=precise)}
    {precise}float squared = reduced * reduced;
    // atan(r) = r + r^3 P(r^2), with 0 <= r <= 1.
    {precise}float series = -0.0023869972f;
    series = 0.013507771f + squared * series;
    series = -0.03587154f + squared * series;
    series = 0.06250169f + squared * series;
    series = -0.0865688f + squared * series;
    series = 0.110337645f + squared * series;
    series = -0.14278568f + squared * series;
    series = 0.1999974f + squared * series;
    series = -0.3333333f + squared * series;
    {precise}float angle = reduced + (reduced * squared) * series;
    if (invert) {{ angle = 1.5707963267948966192f - angle; }}
    if (negativeX) {{ angle = 3.1415926535897932385f - angle; }}
    return asfloat(asuint(angle) | sign);
}}
"""
