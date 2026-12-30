"""The large-angle reduction on 64-bit integer words for Metal.

Both products have 24-bit factors. Each column fits exactly in a binary64
significand, so form it with integer arithmetic instead of emulating each
floating-point multiplication, addition and truncation. Keep the original
order of the floating-point sums that yield the high and low remainder.
The fdlibm digit tables and license are shared with :mod:`.trig`.
"""

from __future__ import annotations

from . import bits, fused, trig

__all__ = ["sources"]

LARGE = trig._REM_PIO2_LARGE
SCALED = bits.PREFIX + "scaled_column"


# Every nonzero column is normal, with at most 51 significant bits. The
# leading bit of the shifted column increments the encoded exponent.
def scale(portable=False):
    """Build the exponent without calling a user-defined bit search."""
    lead = "    uint lead = top == 0u ? uint(findMSB(uint(value))) : 32u + uint(findMSB(top));"
    if portable:
        lead = (
            "    uint word = top == 0u ? uint(value) : top;\n"
            "    int offset = top == 0u ? 0 : 32;\n"
            + fused.PORTABLE_TOP_STEPS
            + "    uint lead = uint(offset) + (word >> 1u);"
        )
    return f"""@source_license(fdlibm)
double {SCALED}(uint64_t value, int scale) {{
    if (value == uint64_t(0u)) {{
        return 0.0;
    }}
    uint top = uint(value >> 32u);
{lead}
    uint64_t column = (uint64_t(uint(1022 + scale) + lead) << 52u) + (value << (52u - lead));
    return {bits.BITS}(uint(column >> 32u), uint(column));
}}"""


def _pi_digit(index, words):
    # PIO2_CHUNKS[k] is a 24-bit integer times 2^(-23 - 24 k).
    high, low = words
    significand = (1 << 52) | ((high & 0xFFFFF) << 32) | low
    exponent = (high >> 20) - 1023
    shift = 52 - exponent - (23 + 24 * index)
    digit = significand >> shift
    if digit >= 1 << 24 or digit << shift != significand:
        from .lowering import Binary64MathError

        raise Binary64MathError(
            f"Metal angle reduction requires an exact 24-bit digit of pi/2 at index {index}",
            target="metal",
        )
    return digit


def _reduction():
    columns = trig._COLUMNS
    top = columns - 1
    chunks = trig._CHUNKS
    # x0, x1, x2 are consecutive base-2^24 digits of the significand,
    # starting with its implicit one and padded at the low end.
    lines = [
        "@source_license(fdlibm)",
        "@precise",
        f"dvec3 {LARGE}(double x) {{",
        f"    uint hx = {bits.HIGH}(x);",
        f"    uint lo = {bits.LOW}(x);",
        "    int e0 = int((hx >> 20u) & 2047u) - 1046;",
        "    uint64_t x0 = uint64_t(0x800000u | ((hx & 0xFFFFFu) << 3u) | (lo >> 29u));",
        "    uint64_t x1 = uint64_t((lo >> 5u) & 0xFFFFFFu);",
        "    uint64_t x2 = uint64_t((lo & 31u) << 19u);",
        "    int jv = e0 > 3 ? int(uint(e0 - 3) / 24u) : 0;",
        "    int q0 = e0 - int(24u * uint(jv + 1));",
    ]
    for m in range(columns + 3):
        lines.append(
            f"    uint64_t g{m} = uint64_t({trig._TWO_OVER_PI_CHUNK}(jv + {m} - 2));"
        )
    # The three terms and incoming carry need at most 50 bits. Distill
    # the low 24 bits first. Leave the top column in z.
    lines.append("    uint64_t z = uint64_t(0u);")
    for k in range(columns + 1):
        j = columns - k
        lines.append(f"    z = x0 * g{j + 2} + x1 * g{j + 1} + x2 * g{j} + (z >> 24u);")
        if k < columns:
            lines.append(f"    uint iq{k} = uint(z) & 0xFFFFFFu;")
    # q0 in [-27, 2] gives the binary point relative to z. Read two
    # quadrant bits and the half-bit on either side of the boundary.
    lines += [
        "    uint left = q0 > 0 ? uint(q0) : 0u;",
        "    uint right = q0 < 0 ? uint(-q0) : 0u;",
        "    uint mask = (1u << right) - 1u;",
        "    uint above = uint(z) & mask;",
        f"    uint quadrant = (((uint(z) >> right) << left) | (iq{top} >> (24u - left))) & 3u;",
        f"    bool fold = right == 0u ? ((iq{top} >> (23u - left)) & 1u) != 0u : above > (mask >> 1u);",
        "    if (fold) {",
        "        quadrant = (quadrant + 1u) & 3u;",
        "        uint carry = 1u;",
    ]
    for k in range(columns):
        lines += [
            f"        iq{k} = (iq{k} ^ 0xFFFFFFu) + carry;",
            f"        carry = iq{k} >> 24u;",
            f"        iq{k} = iq{k} & 0xFFFFFFu;",
        ]
    lines += [
        "        above = ((above ^ mask) + carry) & mask;",
        "    }",
        f"    iq{top} = iq{top} & (0xFFFFFFu >> left);",
        f"    uint iq{columns} = above & 0xFFFFFFu;",
        f"    uint iq{columns + 1} = above >> 24u;",
    ]
    # All terms of a column have the same scale. Five products fit in
    # 51 bits. The first column has scale q0 + 24 - 23.
    digits = [_pi_digit(k, words) for k, words in enumerate(trig.PIO2_CHUNKS)]
    for m in range(chunks):
        terms = [
            f"uint64_t(iq{chunks - 1 - m + k}) * uint64_t({digit}u)"
            for k, digit in enumerate(digits[: m + 1])
        ]
        lines.append(
            f"    double fq{m} = {SCALED}({' + '.join(terms)}, q0 + 1 - {24 * m});"
        )
    lines.append(f"    double sum = fq{chunks - 1};")
    for m in reversed(range(chunks - 1)):
        lines.append(f"    sum = sum + fq{m};")
    lines += [
        "    bool negative = (hx >> 31u) != 0u;",
        "    double y0 = fold != negative ? -sum : sum;",
        "    sum = fq0 - sum;",
    ]
    for m in range(1, chunks):
        lines.append(f"    sum = sum + fq{m};")
    lines += [
        "    double y1 = fold != negative ? -sum : sum;",
        "    if (negative) {",
        "        quadrant = (0u - quadrant) & 3u;",
        "    }",
        "    return dvec3(y0, y1, double(quadrant));",
        "}",
    ]
    return "\n".join(lines)


def sources() -> list[tuple[str, str]]:
    """Replace only the large-angle helper, keeping the shared kernel and digit tables."""
    result = []
    for name, text in trig.sources():
        if name == LARGE:
            result.extend([(SCALED, scale()), (LARGE, _reduction())])
        else:
            result.append((name, text))
    return result
