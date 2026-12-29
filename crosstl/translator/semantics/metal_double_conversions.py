"""Convert a loaded scalar to or from binary64 storage in Metal without FP64."""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .builtin_definitions import parsed_function
from .compute_entry_values import _unique
from .integral_types import INTEGER_REPRESENTATIONS
from .rewrite import call

__all__ = ["convert_double_words", "conversion_operand"]


def conversion_operand(scope, node):
    if not isinstance(node, A.ArrayAccessNode):
        return None
    declared = scope.node_type(node)
    if not isinstance(declared, A.PrimitiveType):
        return None
    if declared.name in {"float", "f32"}:
        return "float"
    integer = INTEGER_REPRESENTATIONS.get(declared.name)
    if integer is None:
        return None
    width, signed = integer
    if width == 64:
        return "int64_t" if signed else "uint64_t"
    return "int" if signed else "uint"


# A normal significand needs 29 more fraction bits. For a subnormal, move
# the leading one to bit 23 and decrease the biased exponent accordingly.
_WIDEN = """
uint64_t NAME(float value) {
    uint bits = asuint(value);
    uint64_t sign = uint64_t(bits & 0x80000000u) << 32u;
    uint exponent = (bits >> 23u) & 255u;
    uint fraction = bits & 0x7fffffu;
    uint power = exponent + 896u;
    if (exponent == 0u) {
        if (fraction == 0u) return sign;
        uint distance = 23u - uint(findMSB(fraction));
        power = 897u - distance;
        fraction = (fraction << distance) & 0x7fffffu;
    }
    if (exponent == 255u) {
        power = 2047u;
        if (fraction != 0u) fraction |= 0x400000u;
    }
    return sign | (uint64_t(power) << 52u) | (uint64_t(fraction) << 29u);
}
"""

# The smallest binary32 subnormal has exponent -149. A value below
# 2**-150 rounds to zero. For exponents -150 through -127 shift the
# significand into units of 2**-149 before rounding once. Include the
# hidden bit in the sum to propagate carries into the exponent field.
_NARROW = """
float NAME(uint64_t bits) {
    uint sign = uint(bits >> 32u) & 0x80000000u;
    uint exponent = uint(bits >> 52u) & 2047u;
    uint64_t implicit = uint64_t(1u) << 52u;
    uint64_t fraction = bits & (implicit - 1u);
    if (exponent == 2047u && fraction != 0u) {
        return asfloat(sign | 0x7fc00000u | uint(fraction >> 29u));
    }
    if (exponent >= 1151u) return asfloat(sign | 0x7f800000u);
    if (exponent < 873u) return asfloat(sign);
    uint distance = exponent < 897u ? 926u - exponent : 29u;
    uint64_t significand = implicit | fraction;
    uint kept = uint(significand >> distance);
    uint64_t half_ulp = uint64_t(1u) << (distance - 1u);
    uint64_t tail = significand & ((half_ulp << 1u) - 1u);
    if (tail > half_ulp || (tail == half_ulp && (kept & 1u) != 0u)) {
        kept += 1u;
    }
    uint base = exponent < 897u ? 0u : (exponent - 897u) << 23u;
    return asfloat(sign | (base + kept));
}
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


def convert_double_words(program, conversions):
    """Insert one conversion per proven load and share each helper definition."""
    if not conversions:
        return
    taken = {
        node.name
        for node in program.walk()
        if isinstance(getattr(node, "name", None), str)
    }
    names = {}
    definitions = []
    for store, conversion in conversions.values():
        if conversion not in names:
            widen, scalar = conversion
            operation = ("from_" if widen else "to_") + scalar
            name = _unique("cgl_binary64_" + operation, taken)
            names[conversion] = name
            if scalar == "float":
                template = _WIDEN if widen else _NARROW
            else:
                template = _from_integer(scalar) if widen else _to_integer(scalar)
            source = template.replace("NAME", name)
            definitions.append(deepcopy(parsed_function(source)))
        store.value = call(names[conversion], [store.value])
    program.functions = definitions + list(program.functions or [])
