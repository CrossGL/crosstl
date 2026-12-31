"""A single rounding of a binary64 multiply-add, including cancellation and subnormal results.

A shader Fma instruction can execute as a separately rounded product and sum. Under fp_ieee
we instead multiply the two 53-bit significands into four 32-bit words, with the least
significant word first. Normalize the product and addend to bit 126, leaving one carry bit.
Alignment can discard bits only when the exponents differ by at least 22. In particular
near cancellation is exact. For a larger difference, jamming the discarded bits into the
lowest bit preserves which side of a rounding boundary the exact sum lies on.

Quiet an input NaN by setting the quiet bit alone, preserving its sign and payload.
With multiple NaNs, use the first in argument order.
Only an invalid operation without a NaN input needs a newly generated NaN.
"""

from .bits import BITS, PREFIX

FMA = PREFIX + "fma"
_MUL = PREFIX + "mul32"
_PRODUCT = PREFIX + "product"
TOP = PREFIX + "top"
_LEFT = PREFIX + "left"
_RIGHT = PREFIX + "right_jam"
_ADD = PREFIX + "combine"
_ROUND = PREFIX + "round_sum"


def sources():
    """CrossGL functions in dependency order. No 64-bit integer support is required."""
    return [
        (_MUL, _MUL_CODE),
        (_PRODUCT, _PRODUCT_CODE),
        (TOP, _TOP_CODE),
        (_LEFT, _LEFT_CODE),
        (_RIGHT, _RIGHT_CODE),
        (_ADD, _ADD_CODE),
        (_ROUND, _ROUND_CODE),
        (FMA, _FMA_CODE),
    ]


# Each partial product plus its carry fits in one word.
_MUL_CODE = f"""uvec2 {_MUL}(uint x, uint y) {{
    uint a = (x & 65535u) * (y & 65535u);
    uint b = (x >> 16u) * (y & 65535u) + (a >> 16u);
    uint c = (b & 65535u) + (x & 65535u) * (y >> 16u);
    uint hi = (x >> 16u) * (y >> 16u) + (b >> 16u) + (c >> 16u);
    return uvec2((c << 16u) | (a & 65535u), hi);
}}"""

_PRODUCT_CODE = f"""uvec4 {_PRODUCT}(uvec2 x, uvec2 y) {{
    uvec2 a = {_MUL}(x.x, y.x);
    uvec2 b = {_MUL}(x.x, y.y);
    uvec2 c = {_MUL}(x.y, y.x);
    uvec2 d = {_MUL}(x.y, y.y);
    uint t = a.y + b.x;
    uint lo = t + c.x;
    uint carry = (t < a.y ? 1u : 0u) + (lo < t ? 1u : 0u);
    uint hi = d.x + b.y + c.y + carry;
    return uvec4(a.x, lo, hi, d.y + (hi < d.x ? 1u : 0u));
}}"""

# All callers have excluded zero. Use one native bit scan unless a program
# function of the same name would intercept the call.
_CHOOSE_WORD = f"""int {TOP}(uvec4 x) {{
    int offset = 0;
    uint word = x.x;
    if (x.y != 0u) {{ offset = 32; word = x.y; }}
    if (x.z != 0u) {{ offset = 64; word = x.z; }}
    if (x.w != 0u) {{ offset = 96; word = x.w; }}
"""

_TOP_CODE = _CHOOSE_WORD + """    return offset + findMSB(word);
}"""

PORTABLE_TOP_STEPS = """    if (word >= 65536u) { word = word >> 16u; offset = offset + 16; }
    if (word >= 256u) { word = word >> 8u; offset = offset + 8; }
    if (word >= 16u) { word = word >> 4u; offset = offset + 4; }
    if (word >= 4u) { word = word >> 2u; offset = offset + 2; }
"""

PORTABLE_TOP = (
    _CHOOSE_WORD + PORTABLE_TOP_STEPS + """    return offset + int(word >> 1u);
}"""
)

_LEFT_CODE = f"""uvec4 {_LEFT}(uvec4 x, int distance) {{
    uvec4 v = x;
    if (distance >= 64) {{ v = uvec4(0u, 0u, v.x, v.y); }}
    if ((distance & 32) != 0) {{ v = uvec4(0u, v.x, v.y, v.z); }}
    uint n = uint(distance) & 31u;
    if (n == 0u) {{ return v; }}
    return (v << n) | (uvec4(0u, v.x, v.y, v.z) >> (32u - n));
}}"""

_RIGHT_CODE = f"""uvec4 {_RIGHT}(uvec4 x, int distance) {{
    uvec4 v = x;
    uint lost = 0u;
    if (distance >= 128) {{
        lost = x.x | x.y | x.z | x.w;
        return uvec4(lost != 0u ? 1u : 0u, 0u, 0u, 0u);
    }}
    if (distance >= 64) {{
        lost = v.x | v.y;
        v = uvec4(v.z, v.w, 0u, 0u);
    }}
    if ((distance & 32) != 0) {{
        lost = lost | v.x;
        v = uvec4(v.y, v.z, v.w, 0u);
    }}
    uint n = uint(distance) & 31u;
    if (n != 0u) {{
        lost = lost | (v.x << (32u - n));
        v = (v >> n) | (uvec4(v.y, v.z, v.w, 0u) << (32u - n));
    }}
    v.x = v.x | (lost != 0u ? 1u : 0u);
    return v;
}}"""

# Magnitudes are ordered before subtraction. Complementing the smaller one and
# adding one lets the two paths share the same carry chain.
_ADD_CODE = f"""uvec4 {_ADD}(uvec4 a, uvec4 b, bool negate) {{
    uvec4 v = negate ? ~b : b;
    uint c = negate ? 1u : 0u;
    uint x = a.x + v.x + c;
    c = (x < a.x || (c != 0u && x == a.x)) ? 1u : 0u;
    uint y = a.y + v.y + c;
    c = (y < a.y || (c != 0u && y == a.y)) ? 1u : 0u;
    uint z = a.z + v.z + c;
    c = (z < a.z || (c != 0u && z == a.z)) ? 1u : 0u;
    return uvec4(x, y, z, a.w + v.w + c);
}}"""

# Bit 1 is the half-ulp and bit 0 the sticky bit. For a subnormal use the
# minimum spacing from the start, so there is only one rounding.
_ROUND_CODE = f"""double {_ROUND}(uvec4 magnitude, int scale, uint signbit) {{
    if ((magnitude.x | magnitude.y | magnitude.z | magnitude.w) == 0u) {{
        return {BITS}(0u, 0u);
    }}
    int exponent = scale + {TOP}(magnitude) - 126;
    if (exponent > 1023) {{ return {BITS}(signbit | 0x7FF00000u, 0u); }}
    int normal = exponent < -1022 ? -1022 : exponent;
    int shift = 72 + normal - scale;
    uvec4 v;
    if (shift < 0) {{
        v = {_LEFT}(magnitude, -shift);
    }} else {{
        v = {_RIGHT}(magnitude, shift);
    }}
    uint lo = (v.x >> 2u) | (v.y << 30u);
    uint hi = (v.y >> 2u) + (uint(normal + 1022) << 20u);
    if ((v.x & 2u) != 0u && (v.x & 5u) != 0u) {{
        lo = lo + 1u;
        hi = hi + (lo == 0u ? 1u : 0u);
    }}
    return {BITS}(signbit | hi, lo);
}}"""

_FMA_CODE = f"""double {FMA}(double x, double y, double z) {{
    uvec2 a = unpackDouble2x32(x);
    uvec2 b = unpackDouble2x32(y);
    uvec2 c = unpackDouble2x32(z);
    uint ps = (a.y ^ b.y) & 0x80000000u;
    uint zs = c.y & 0x80000000u;
    int ex = int((a.y >> 20u) & 2047u);
    int ey = int((b.y >> 20u) & 2047u);
    int ez = int((c.y >> 20u) & 2047u);
    uint ax = a.y & 0xFFFFFu;
    uint bx = b.y & 0xFFFFFu;
    uint cx = c.y & 0xFFFFFu;
    bool zeroProduct = (ex == 0 && (a.x | ax) == 0u) || (ey == 0 && (b.x | bx) == 0u);
    if (ex == 2047 || ey == 2047 || ez == 2047) {{
        if (ex == 2047 && (a.x | ax) != 0u) {{ return {BITS}(a.y | 0x80000u, a.x); }}
        if (ey == 2047 && (b.x | bx) != 0u) {{ return {BITS}(b.y | 0x80000u, b.x); }}
        if (ez == 2047 && (c.x | cx) != 0u) {{ return {BITS}(c.y | 0x80000u, c.x); }}
        if (ex == 2047 || ey == 2047) {{
            if (zeroProduct || (ez == 2047 && ps != zs)) {{ return {BITS}(0x7FF80000u, 0u); }}
            return {BITS}(ps | 0x7FF00000u, 0u);
        }}
        return z;
    }}
    if (zeroProduct) {{
        if (ez == 0 && (c.x | cx) == 0u) {{ return {BITS}(ps & zs, 0u); }}
        return z;
    }}
    a.y = ax | (ex != 0 ? 0x100000u : 0u);
    b.y = bx | (ey != 0 ? 0x100000u : 0u);
    c.y = cx | (ez != 0 ? 0x100000u : 0u);
    uvec4 product = {_PRODUCT}(a, b);
    int ptop = {TOP}(product);
    int pe = (ex == 0 ? 1 : ex) + (ey == 0 ? 1 : ey) - 2150 + ptop;
    uvec4 p = {_LEFT}(product, 126 - ptop);
    if ((c.x | c.y) != 0u) {{
        uvec4 addend = uvec4(c.x, c.y, 0u, 0u);
        int ztop = {TOP}(addend);
        int ze = (ez == 0 ? 1 : ez) - 1075 + ztop;
        uvec4 q = {_LEFT}(addend, 126 - ztop);
        // The addend has no bits below q.z. On a tie the product is at least as large.
        bool larger = ze > pe || (ze == pe && (q.w > p.w || (q.w == p.w && q.z > p.z)));
        uvec4 aligned = {_RIGHT}(larger ? p : q, larger ? ze - pe : pe - ze);
        p = {_ADD}(larger ? q : p, aligned, ps != zs);
        ps = larger ? zs : ps;
        pe = larger ? ze : pe;
    }}
    return {_ROUND}(p, pe, ps);
}}"""
