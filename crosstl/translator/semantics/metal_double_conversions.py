"""Convert a loaded float to or from binary64 storage in Metal without FP64."""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .builtin_definitions import parsed_function
from .compute_entry_values import _unique
from .rewrite import call

__all__ = ["convert_double_words", "float_buffer_element"]


def float_buffer_element(scope, node):
    if not isinstance(node, A.ArrayAccessNode):
        return False
    declared = scope.node_type(node)
    return isinstance(declared, A.PrimitiveType) and declared.name in {"float", "f32"}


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
    for store, widen in conversions.values():
        if widen not in names:
            operation = "from_float" if widen else "to_float"
            name = _unique("cgl_binary64_" + operation, taken)
            names[widen] = name
            source = (_WIDEN if widen else _NARROW).replace("NAME", name)
            definitions.append(deepcopy(parsed_function(source)))
        store.value = call(names[widen], [store.value])
    program.functions = definitions + list(program.functions or [])
