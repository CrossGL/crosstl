"""CrossGL helper functions that compute 64-bit integers in pairs of 32-bit words.

:mod:`.wide_integers` keeps a 64-bit integer in a ``uvec2`` whose ``x`` is the low word and ``y`` the high word, as
memory holds it in little-endian order. The functions here take and return such pairs. Arithmetic wraps modulo 2^64.
A signed value is the two's complement pair, so ``add``, ``sub`` and ``mul`` serve both kinds.

Division by zero is undefined in every source language; here ``x / 0`` is ``x`` and ``x % 0`` is ``0``, as WGSL
defines them for 32-bit integers (section 8.7). A shift count is taken modulo 64.
"""

from __future__ import annotations

import functools

from .rewrite import clone

__all__ = ["PREFIX", "closure", "helper_function", "vector_structure", "HELPERS"]

PREFIX = "cgl_wide_"

# name -> (helpers it calls, definition)
HELPERS = {
    "from_int": (
        (),
        """
uvec2 cgl_wide_from_int(int value) {
    return uvec2(uint(value), value < 0 ? 0xffffffffu : 0u);
}
""",
    ),
    "truth": (
        (),
        """
bool cgl_wide_truth(uvec2 a) {
    return (a.x | a.y) != 0u;
}
""",
    ),
    "add": (
        (),
        """
uvec2 cgl_wide_add(uvec2 a, uvec2 b) {
    uint low = a.x + b.x;
    return uvec2(low, a.y + b.y + (low < a.x ? 1u : 0u));
}
""",
    ),
    "sub": (
        (),
        """
uvec2 cgl_wide_sub(uvec2 a, uvec2 b) {
    return uvec2(a.x - b.x, a.y - b.y - (a.x < b.x ? 1u : 0u));
}
""",
    ),
    "neg": (
        (),
        """
uvec2 cgl_wide_neg(uvec2 a) {
    return uvec2(0u - a.x, 0u - a.y - (a.x != 0u ? 1u : 0u));
}
""",
    ),
    "mul": (
        (),
        """
uvec2 cgl_wide_mul(uvec2 a, uvec2 b) {
    uint al = a.x & 0xffffu;
    uint ah = a.x >> 16u;
    uint bl = b.x & 0xffffu;
    uint bh = b.x >> 16u;
    uint low = al * bl;
    uint middle = ah * bl + (low >> 16u);
    uint other = al * bh + (middle & 0xffffu);
    uint high = ah * bh + (middle >> 16u) + (other >> 16u);
    return uvec2((low & 0xffffu) | (other << 16u), high + a.x * b.y + a.y * b.x);
}
""",
    ),
    "eq": (
        (),
        """
bool cgl_wide_eq(uvec2 a, uvec2 b) {
    return a.x == b.x && a.y == b.y;
}
""",
    ),
    "ult": (
        (),
        """
bool cgl_wide_ult(uvec2 a, uvec2 b) {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}
""",
    ),
    "ilt": (
        ("ult",),
        """
bool cgl_wide_ilt(uvec2 a, uvec2 b) {
    return cgl_wide_ult(uvec2(a.x, a.y ^ 0x80000000u), uvec2(b.x, b.y ^ 0x80000000u));
}
""",
    ),
    "shl": (
        (),
        """
uvec2 cgl_wide_shl(uvec2 a, uint count) {
    uint n = count & 63u;
    if (n == 0u) {
        return a;
    }
    if (n >= 32u) {
        return uvec2(0u, a.x << (n - 32u));
    }
    return uvec2(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}
""",
    ),
    "ushr": (
        (),
        """
uvec2 cgl_wide_ushr(uvec2 a, uint count) {
    uint n = count & 63u;
    if (n == 0u) {
        return a;
    }
    if (n >= 32u) {
        return uvec2(a.y >> (n - 32u), 0u);
    }
    return uvec2((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}
""",
    ),
    "ishr": (
        ("ushr",),
        """
uvec2 cgl_wide_ishr(uvec2 a, uint count) {
    uint flip = (a.y & 0x80000000u) != 0u ? 0xffffffffu : 0u;
    uvec2 shifted = cgl_wide_ushr(uvec2(a.x ^ flip, a.y ^ flip), count);
    return uvec2(shifted.x ^ flip, shifted.y ^ flip);
}
""",
    ),
    "divided": (
        ("ult", "sub"),
        """
uvec4 cgl_wide_divided(uvec2 a, uvec2 b) {
    if (b.x == 0u && b.y == 0u) {
        return uvec4(a.x, a.y, 0u, 0u);
    }
    if (a.y == 0u && b.y == 0u) {
        return uvec4(a.x / b.x, 0u, a.x % b.x, 0u);
    }
    uvec2 quotient = a;
    uvec2 rest = uvec2(0u, 0u);
    for (int i = 0; i < 64; i = i + 1) {
        uint carry = rest.y >> 31u;
        rest = uvec2((rest.x << 1u) | (quotient.y >> 31u), (rest.y << 1u) | (rest.x >> 31u));
        quotient = uvec2(quotient.x << 1u, (quotient.y << 1u) | (quotient.x >> 31u));
        if (carry != 0u || !cgl_wide_ult(rest, b)) {
            rest = cgl_wide_sub(rest, b);
            quotient.x = quotient.x | 1u;
        }
    }
    return uvec4(quotient.x, quotient.y, rest.x, rest.y);
}
""",
    ),
    "udiv": (
        ("divided",),
        """
uvec2 cgl_wide_udiv(uvec2 a, uvec2 b) {
    return cgl_wide_divided(a, b).xy;
}
""",
    ),
    "urem": (
        ("divided",),
        """
uvec2 cgl_wide_urem(uvec2 a, uvec2 b) {
    return cgl_wide_divided(a, b).zw;
}
""",
    ),
    "iabs": (
        ("neg",),
        """
uvec2 cgl_wide_iabs(uvec2 a) {
    if ((a.y & 0x80000000u) != 0u) {
        return cgl_wide_neg(a);
    }
    return a;
}
""",
    ),
    "idiv": (
        ("divided", "iabs", "neg"),
        """
uvec2 cgl_wide_idiv(uvec2 a, uvec2 b) {
    uvec2 quotient = cgl_wide_divided(cgl_wide_iabs(a), cgl_wide_iabs(b)).xy;
    if (((a.y ^ b.y) & 0x80000000u) != 0u) {
        return cgl_wide_neg(quotient);
    }
    return quotient;
}
""",
    ),
    "irem": (
        ("divided", "iabs", "neg"),
        """
uvec2 cgl_wide_irem(uvec2 a, uvec2 b) {
    uvec2 rest = cgl_wide_divided(cgl_wide_iabs(a), cgl_wide_iabs(b)).zw;
    if ((a.y & 0x80000000u) != 0u) {
        return cgl_wide_neg(rest);
    }
    return rest;
}
""",
    ),
    "umin": (
        ("ult",),
        """
uvec2 cgl_wide_umin(uvec2 a, uvec2 b) {
    if (cgl_wide_ult(b, a)) {
        return b;
    }
    return a;
}
""",
    ),
    "umax": (
        ("ult",),
        """
uvec2 cgl_wide_umax(uvec2 a, uvec2 b) {
    if (cgl_wide_ult(a, b)) {
        return b;
    }
    return a;
}
""",
    ),
    "imin": (
        ("ilt",),
        """
uvec2 cgl_wide_imin(uvec2 a, uvec2 b) {
    if (cgl_wide_ilt(b, a)) {
        return b;
    }
    return a;
}
""",
    ),
    "imax": (
        ("ilt",),
        """
uvec2 cgl_wide_imax(uvec2 a, uvec2 b) {
    if (cgl_wide_ilt(a, b)) {
        return b;
    }
    return a;
}
""",
    ),
    "umulhi": (
        ("mul", "add"),
        """
uvec2 cgl_wide_umulhi(uvec2 a, uvec2 b) {
    uvec2 low = cgl_wide_mul(uvec2(a.x, 0u), uvec2(b.x, 0u));
    uvec2 cross = cgl_wide_mul(uvec2(a.y, 0u), uvec2(b.x, 0u));
    uvec2 other = cgl_wide_mul(uvec2(a.x, 0u), uvec2(b.y, 0u));
    uvec2 middle = cgl_wide_add(cross, uvec2(low.y, 0u));
    uvec2 carry = cgl_wide_add(other, uvec2(middle.x, 0u));
    uvec2 high = cgl_wide_mul(uvec2(a.y, 0u), uvec2(b.y, 0u));
    return cgl_wide_add(cgl_wide_add(high, uvec2(middle.y, 0u)), uvec2(carry.y, 0u));
}
""",
    ),
    "imulhi": (
        ("umulhi", "sub"),
        """
uvec2 cgl_wide_imulhi(uvec2 a, uvec2 b) {
    uvec2 high = cgl_wide_umulhi(a, b);
    if ((a.y & 0x80000000u) != 0u) {
        high = cgl_wide_sub(high, b);
    }
    if ((b.y & 0x80000000u) != 0u) {
        high = cgl_wide_sub(high, a);
    }
    return high;
}
""",
    ),
    "ones": (
        (),
        """
uint cgl_wide_ones(uvec2 a) {
    return uint(bitCount(a.x)) + uint(bitCount(a.y));
}
""",
    ),
    "lowest_bit": (
        (),
        """
int cgl_wide_lowest_bit(uvec2 a) {
    if (a.x != 0u) {
        return int(findLSB(a.x));
    }
    if (a.y != 0u) {
        return int(findLSB(a.y)) + 32;
    }
    return -1;
}
""",
    ),
    "highest_bit": (
        (),
        """
int cgl_wide_highest_bit(uvec2 a) {
    if (a.y != 0u) {
        return int(findMSB(a.y)) + 32;
    }
    if (a.x != 0u) {
        return int(findMSB(a.x));
    }
    return -1;
}
""",
    ),
    "reversed": (
        (),
        """
uvec2 cgl_wide_reversed(uvec2 a) {
    return uvec2(bitfieldReverse(a.y), bitfieldReverse(a.x));
}
""",
    ),
    # The top 32 bits, with a last bit that tells whether a lower bit is set, round to binary32 as the whole does.
    "u_to_float": (
        ("shl",),
        """
float cgl_wide_u_to_float(uvec2 a) {
    if (a.y == 0u) {
        return float(a.x);
    }
    uint shift = 0u;
    uint high = a.y;
    while ((high & 0x80000000u) == 0u) {
        high = high << 1u;
        shift = shift + 1u;
    }
    uvec2 top = cgl_wide_shl(a, shift);
    return float(top.y | (top.x != 0u ? 1u : 0u)) * float(1u << (31u - shift)) * 2.0;
}
""",
    ),
    "i_to_float": (
        ("u_to_float", "neg"),
        """
float cgl_wide_i_to_float(uvec2 a) {
    if ((a.y & 0x80000000u) != 0u) {
        return -cgl_wide_u_to_float(cgl_wide_neg(a));
    }
    return cgl_wide_u_to_float(a);
}
""",
    ),
    "u_from_float": (
        (),
        """
uvec2 cgl_wide_u_from_float(float value) {
    if (value < 4294967296.0) {
        return uvec2(uint(value), 0u);
    }
    uint high = uint(value / 4294967296.0);
    return uvec2(uint(value - float(high) * 4294967296.0), high);
}
""",
    ),
    "i_from_float": (
        ("u_from_float", "neg"),
        """
uvec2 cgl_wide_i_from_float(float value) {
    if (value < 0.0) {
        return cgl_wide_neg(cgl_wide_u_from_float(-value));
    }
    return cgl_wide_u_from_float(value);
}
""",
    ),
    "nearest": (
        ("i_from_float",),
        """
uvec2 cgl_wide_nearest(float value) {
    return cgl_wide_i_from_float(roundEven(value));
}
""",
    ),
    # Halfway cases away from zero, as C's round.
    "rounded": (
        ("i_from_float",),
        """
uvec2 cgl_wide_rounded(float value) {
    float whole = trunc(value);
    if (abs(value - whole) >= 0.5) {
        whole = whole + (value < 0.0 ? -1.0 : 1.0);
    }
    return cgl_wide_i_from_float(whole);
}
""",
    ),
}


@functools.lru_cache(maxsize=None)
def _parsed(name):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources
    from .wide_integer_vectors import SLOT, lane_source, structure_source

    register_default_sources()
    structure = isinstance(name, int) or name == SLOT
    if structure:
        source = structure_source(name)
    else:
        source = HELPERS[name][1] if isinstance(name, str) else lane_source(name)
    text = "shader __cgl_wide_helpers {\n" + source + "\n}\n"
    program = SOURCE_REGISTRY.get("cgl").parse(text)
    (parsed,) = program.structs if structure else program.functions
    return parsed


def helper_function(name):
    """A fresh copy of a helper's ``FunctionNode``; a tuple names a lane helper of :mod:`.wide_integer_vectors`."""
    return clone(_parsed(name))


def vector_structure(lanes):
    """A fresh copy of the structure that holds a vector of ``lanes`` 64-bit integers, or of ``SLOT``."""
    return clone(_parsed(lanes))


def closure(names):
    """``names`` and every helper they call, a callee before its callers."""
    from .wide_integer_vectors import lane_dependencies

    needed = set()
    lanes = sorted((name for name in names if isinstance(name, tuple)), key=str)
    pending = [name for name in names if isinstance(name, str)]
    pending += [name for key in lanes for name in lane_dependencies(key)]
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            pending.extend(HELPERS[name][0])
    return [name for name in HELPERS if name in needed] + lanes
