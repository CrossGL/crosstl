"""Convert a loaded scalar to or from binary64 storage in Metal without FP64."""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .builtin_definitions import parsed_function
from .compute_entry_values import _unique
from .integral_types import INTEGER_REPRESENTATIONS
from .rewrite import call

__all__ = ["UNSIGNED64_NAMES", "convert_double_words", "conversion_operand"]

UNSIGNED64_NAMES = frozenset(
    name for name, layout in INTEGER_REPRESENTATIONS.items() if layout == (64, False)
)


def conversion_operand(scope, node, source_backend):
    if not isinstance(node, A.ArrayAccessNode):
        return None
    declared = scope.node_type(node)
    if not isinstance(declared, A.PrimitiveType):
        return None
    if declared.name in {"float", "f32"}:
        return "float"
    if declared.name in {"half", "f16"}:
        return "half"
    if source_backend == "cuda" and declared.name == "bfloat16":
        return "bfloat16"
    integer = INTEGER_REPRESENTATIONS.get(declared.name)
    if integer is None:
        return None
    width, signed = integer
    if width == 64:
        return "int64_t" if signed else "uint64_t"
    return "int" if signed else "uint"


# Exponent and fraction widths of the source or destination word.
_FLOATS = {"float": (8, 23), "half": (5, 10), "bfloat16": (8, 7)}


def _from_float(scalar, source_backend):
    exponent_bits, fraction_bits = _FLOATS[scalar]
    sign = 1 << (exponent_bits + fraction_bits)
    special = (1 << exponent_bits) - 1
    bias_delta = 1023 - (special >> 1)
    mask = (1 << fraction_bits) - 1
    load = "asuint(value)" if scalar == "float" else "uint(as_type<ushort>(value))"
    nan = f"fraction |= {1 << (fraction_bits - 1)}u;"
    if scalar == "half" and source_backend == "cuda":
        # CUDA's __half::operator float() goes through __half2float,
        # which maps a NaN to the positive float word 0x7fffffff.
        nan = "return (uint64_t(0x7fffffffu) << 32u) | uint64_t(0xe0000000u);"
    # For a subnormal, move the leading one to the implicit bit and
    # decrease the biased exponent by the distance moved.
    return f"""
uint64_t NAME({scalar} value) {{
    uint bits = {load};
    uint64_t sign = uint64_t(bits & {sign}u) << {63 - exponent_bits - fraction_bits}u;
    uint exponent = (bits >> {fraction_bits}u) & {special}u;
    uint fraction = bits & {mask}u;
    uint power = exponent + {bias_delta}u;
    if (exponent == 0u) {{
        if (fraction == 0u) return sign;
        uint distance = {fraction_bits}u - uint(findMSB(fraction));
        power = {bias_delta + 1}u - distance;
        fraction = (fraction << distance) & {mask}u;
    }}
    if (exponent == {special}u) {{
        power = 2047u;
        if (fraction != 0u) {nan}
    }}
    return sign | (uint64_t(power) << 52u) | (uint64_t(fraction) << {52 - fraction_bits}u);
}}
"""


def _to_float(scalar, source_backend):
    exponent_bits, fraction_bits = _FLOATS[scalar]
    sign = 1 << (exponent_bits + fraction_bits)
    special = (1 << exponent_bits) - 1
    infinity = special << fraction_bits
    bias_delta = 1023 - (special >> 1)
    distance = 52 - fraction_bits
    quiet = infinity | (1 << (fraction_bits - 1))
    nan = f"sign | {quiet}u | uint(fraction >> {distance}u)"
    if source_backend == "cuda" and scalar != "float":
        # CUDA's __double2half and __double2bfloat16 both produce 0x7fff.
        nan = "0x7fffu"

    def result(word):
        if scalar == "float":
            return f"asfloat({word})"
        return f"as_type<{scalar}>(uint16_t({word}))"

    # Shift into units of the destination's smallest subnormal before
    # rounding. Going through float can turn a near tie into an exact tie.
    # Including the implicit bit in the sum carries into the exponent.
    first_normal = bias_delta + 1
    return f"""
{scalar} NAME(uint64_t bits) {{
    uint sign = uint(bits >> {63 - exponent_bits - fraction_bits}u) & {sign}u;
    uint exponent = uint(bits >> 52u) & 2047u;
    uint64_t implicit = uint64_t(1u) << 52u;
    uint64_t fraction = bits & (implicit - 1u);
    if (exponent == 2047u && fraction != 0u) {{
        return {result(nan)};
    }}
    if (exponent >= {bias_delta + special}u) return {result(f"sign | {infinity}u")};
    if (exponent < {bias_delta - fraction_bits}u) return {result("sign")};
    uint distance = exponent < {first_normal}u ? {first_normal + distance}u - exponent : {distance}u;
    uint64_t significand = implicit | fraction;
    uint kept = uint(significand >> distance);
    uint64_t half_ulp = uint64_t(1u) << (distance - 1u);
    uint64_t tail = significand & ((half_ulp << 1u) - 1u);
    if (tail > half_ulp || (tail == half_ulp && (kept & 1u) != 0u)) {{
        kept += 1u;
    }}
    uint base = exponent < {first_normal}u ? 0u : (exponent - {first_normal}u) << {fraction_bits}u;
    return {result("sign | (base + kept)")};
}}
"""


# A 32-bit parameter also holds narrow integer loads. A conversion to
# double is exact through 32 bits. A 64-bit input may lose up to 11
# bits, so round once to nearest, ties to even. Adding the leading bit to
# the biased exponent handles a carry from the rounded significand.
def _from_integer(scalar):
    wide = scalar in {"int64_t", "uint64_t"}
    unsigned = "uint64_t" if wide else "uint"
    start = f"uint64_t NAME({scalar} value) {{\n"
    if scalar == unsigned:
        start += f"    {unsigned} magnitude = value;\n"
        sign = ""
    else:
        # Unsigned subtraction also handles the most negative signed value.
        start += f"""
    {unsigned} raw = {unsigned}(value);
    {unsigned} magnitude = value < 0 ? {unsigned}(0u) - raw : raw;
    uint64_t sign = uint64_t(value) & (uint64_t(1u) << 63u);
"""
        sign = "sign | "
    start += "    if (magnitude == 0u) return uint64_t(0u);\n"
    if wide:
        start += """
    uint high = uint(magnitude >> 32u);
    uint power = high == 0u ? uint(findMSB(uint(magnitude))) : 32u + uint(findMSB(high));
    uint64_t kept;
    if (power <= 52u) {
        kept = magnitude << (52u - power);
    } else {
        uint distance = power - 52u;
        kept = magnitude >> distance;
        uint64_t half_ulp = uint64_t(1u) << (distance - 1u);
        uint64_t tail = magnitude & ((half_ulp << 1u) - 1u);
        if (tail > half_ulp || (tail == half_ulp && (kept & 1u) != 0u)) {
            kept += 1u;
        }
    }
"""
    else:
        start += """
    uint power = uint(findMSB(magnitude));
    uint64_t kept = uint64_t(magnitude) << (52u - power);
"""
    return start + f"    return {sign}((uint64_t(1022u + power) << 52u) + kept);\n}}"


# PTX cvt.rzi.{s,u}{32,64}.f64 truncates toward zero and clamps to the
# destination range. A NaN maps to the high bit. NVCC converts to 32 bits
# before storing a byte or halfword. HIP agrees on all in-range inputs.
def _to_integer(scalar):
    wide = scalar in {"int64_t", "uint64_t"}
    signed = scalar in {"int", "int64_t"}
    width = 64 if wide else 32
    limit = 1023 + width - int(signed)
    start = f"""
{scalar} NAME(uint64_t bits) {{
    uint exponent = uint(bits >> 52u) & 2047u;
    if (exponent < 1023u) return {scalar}(0u);
    bool negative = (bits >> 63u) != 0u;
    uint64_t implicit = uint64_t(1u) << 52u;
    uint64_t fraction = bits & (implicit - 1u);
    bool nan_input = exponent == 2047u && fraction != 0u;
"""
    if signed:
        start += f"""
    {scalar} largest = {scalar}((uint64_t(1u) << {width - 1}u) - 1u);
    if (exponent >= {limit}u) return negative || nan_input ? -largest - 1 : largest;
"""
    else:
        start += f"""
    if (nan_input) return {scalar}(1u) << {width - 1}u;
    if (negative) return {scalar}(0u);
    if (exponent >= {limit}u) return {scalar}(0u) - 1u;
"""
    # Only a 64-bit result may require a left shift. The range checks
    # ensure that neither shift reaches the width of the operand.
    start += "    uint64_t significand = implicit | fraction;\n"
    magnitude = "significand >> (1075u - exponent)"
    if wide:
        magnitude = (
            "exponent > 1075u ? significand << (exponent - 1075u) : " + magnitude
        )
    result = "negative ? -value : value" if signed else "value"
    return (
        start + f"    {scalar} value = {scalar}({magnitude});\n    return {result};\n}}"
    )


# The first input is the result of _from_integer("uint64_t"). PTX
# cvt.rzi.u64.f64 clamps the product and maps NaNs to bit 63. This also
# covers zero times either infinity. A subnormal scale cannot produce
# even one after multiplication by any unsigned 64-bit coordinate.
#
# Two 53-bit significands give a 105- or 106-bit product. Form both
# words from 32-bit parts. The middle sum needs at most 54 bits. Bit 105
# determines the normalization shift. Round the entire product once to
# nearest, ties even, before truncating. A carry can reach the next
# integer or overflow the unsigned range, so keep it through the shift.
# Subtract both exponent biases (2 * 1023). Powers below -2 cannot
# reach one even after normalization and rounding. The remaining
# integer shift removes the 52 fraction bits and applies that power.
_SCALED_INDEX = """
uint64_t NAME(uint64_t coordinate_bits, uint64_t scale_bits) {
    uint scale_power = uint(scale_bits >> 52u) & 2047u;
    uint64_t implicit = uint64_t(1u) << 52u;
    uint64_t mask = implicit - 1u;
    if (scale_power == 2047u && ((scale_bits & mask) != 0u || coordinate_bits == 0u)) {
        return uint64_t(1u) << 63u;
    }
    if ((scale_bits >> 63u) != 0u || coordinate_bits == 0u) return uint64_t(0u);
    int power = int(coordinate_bits >> 52u) + int(scale_power) - 2046;
    if (power < -2) return uint64_t(0u);
    if (power >= 64) return uint64_t(0u) - 1u;

    uint64_t x = implicit | (coordinate_bits & mask);
    uint64_t y = implicit | (scale_bits & mask);
    uint64_t lo_x = uint64_t(uint(x));
    uint64_t lo_y = uint64_t(uint(y));
    uint64_t hi_x = x >> 32u;
    uint64_t hi_y = y >> 32u;
    uint64_t bottom = lo_x * lo_y;
    uint64_t middle = hi_x * lo_y + hi_y * lo_x + (bottom >> 32u);
    uint64_t low = (middle << 32u) | uint64_t(uint(bottom));
    uint64_t high = hi_x * hi_y + (middle >> 32u);

    uint extra = uint(high >> 41u);
    power += int(extra);
    uint distance = 52u + extra;
    uint64_t kept = (high << (64u - distance)) | (low >> distance);
    uint64_t half_ulp = uint64_t(1u) << (distance - 1u);
    uint64_t tail = low & ((half_ulp << 1u) - 1u);
    if (tail > half_ulp || (tail == half_ulp && (kept & 1u) != 0u)) {
        kept += 1u;
    }
    if (power >= 64 || (power == 63 && kept == (implicit << 1u))) {
        return uint64_t(0u) - 1u;
    }
    if (power > 52) return kept << uint(power - 52);
    return kept >> uint(52 - power);
}
"""


def convert_double_words(program, conversions, source_backend, scaled_indices):
    """Share each conversion helper across proven loads and scaled indices."""
    if not conversions and not scaled_indices:
        return
    taken = {
        node.name
        for node in program.walk()
        if isinstance(getattr(node, "name", None), str)
    }
    names = {}
    definitions = []

    def definition(conversion):
        if conversion not in names:
            widen, scalar = conversion
            operation = ("from_" if widen else "to_") + scalar
            name = _unique("cgl_binary64_" + operation, taken)
            names[conversion] = name
            if scalar in _FLOATS:
                build = _from_float if widen else _to_float
                template = build(scalar, source_backend)
            else:
                template = _from_integer(scalar) if widen else _to_integer(scalar)
            source = template.replace("NAME", name)
            definitions.append(deepcopy(parsed_function(source)))
        return names[conversion]

    for site, conversion in conversions.values():
        helper = definition(conversion)
        if isinstance(site, A.FunctionCallNode):
            # Replace the constructor itself, keeping its argument exactly once.
            site.function = site.name = A.IdentifierNode(helper)
        else:
            site.value = call(helper, [site.value])
    if scaled_indices:
        widen = definition((True, "uint64_t"))
        name = _unique("cgl_binary64_scaled_index", taken)
        definitions.append(
            deepcopy(parsed_function(_SCALED_INDEX.replace("NAME", name)))
        )
        for site in scaled_indices.values():
            product = site.arguments[0]
            site.function = site.name = A.IdentifierNode(name)
            site.arguments = site.args = [call(widen, [product.left]), product.right]
    program.functions = definitions + list(program.functions or [])
