"""CrossGL definitions of the built-in functions of ``double`` that some targets declare for ``float`` only.

HLSL has ``double`` arithmetic, comparisons, ``abs``, ``min``, ``max``, ``clamp``, ``sign`` and ``fma``, but its other
functions take ``float``: DXC converts a ``double`` operand of ``frac`` or ``length`` with a warning at most, which
rounds it to 24 bits, turns values above 3.4e38 into infinities, and rejects ``dot``. GLSL.std.450 and GLSL lack
``degrees`` and ``radians`` of ``double``. :mod:`.builtin_definitions` replaces those calls by the functions here, and
:mod:`.libm_binary64` the ``floor`` and ``sqrt`` they call. No shading language has ``logb`` and ``signbit``.

A constant that ``float`` cannot hold is written as its two words, because an unsuffixed CrossGL literal reaches GLSL
and SPIR-V as a ``float``. NaN and infinity are found in the words, which no compiler folds away.
"""

from __future__ import annotations

import re

__all__ = ["DOUBLE_COMPONENTS", "DOUBLE_GEOMETRY", "HLSL_DOUBLES", "double_geometry"]

_LANES = "xyzw"
_WORDS = (
    "uvec2 words = unpackDouble2x32(x);\n    uint high = words.y & 0x7FFFFFFFu;\n    "
)


def _double(high, low):
    return f"packDouble2x32(uvec2(0x{low:08X}u, 0x{high:08X}u))"


_LDEXP = f"""
    T value = x;
    int left = clamp(exponent, -3200, 3200);
    for (int step = 0; step < 3; step++) {{
        if (left > 1023) {{
            value = value * {_double(0x7FE00000, 0)};
            left = left - 1023;
        }} else if (left < -1022) {{
            value = value * {_double(0x03600000, 0)};
            left = left + 969;
        }}
    }}
    return value * packDouble2x32(uvec2(0u, uint(clamp(left, -1022, 1023) + 1023) << 20u));"""

_FREXP = f"""
    uvec2 words = unpackDouble2x32(x);
    int shift = 1022;
    if ((words.y & 0x7FF00000u) == 0u) {{
        words = unpackDouble2x32(x * {_double(0x43500000, 0)});
        shift = 1076;
    }}
    uint field = (words.y >> 20u) & 2047u;
    if (field == 0u || field == 2047u) {{
        exponent = 0;
        return x;
    }}
    exponent = int(field) - shift;
    return packDouble2x32(uvec2(words.x, (words.y & 0x800FFFFFu) | 0x3FE00000u));"""

_LOGB = f"""
    uvec2 words = unpackDouble2x32(x);
    uint high = words.y & 0x7FFFFFFFu;
    if (high >= 0x7FF00000u) {{
        return x * x;
    }}
    if ((high | words.x) == 0u) {{
        return {_double(0xFFF00000, 0)};
    }}
    if (high < 0x00100000u) {{
        high = unpackDouble2x32(x * {_double(0x43500000, 0)}).y & 0x7FFFFFFFu;
        return T(int(high >> 20u) - 1077);
    }}
    return T(int(high >> 20u) - 1023);"""

# The fraction keeps the sign of ``x`` where it is zero, and an infinity has none.
_MODF = f"""
    {_WORDS}T kept = trunc(x);
    whole = kept;
    T part = high == 0x7FF00000u && words.x == 0u ? T(0.0) : x - kept;
    uvec2 bits = unpackDouble2x32(part);
    return packDouble2x32(uvec2(bits.x, bits.y | (words.y & 0x80000000u)));"""

_D = "f64"
# The definitions of one component, in the form of :data:`.builtin_definitions._COMPONENTS`.
DOUBLE_COMPONENTS = {
    # ``exp2(x * log2(10))`` multiplies the rounding of the product by ``x``.
    "exp10.d": (_D, "T", "T x", "return pow(T(10.0), x);"),
    "fract.d": (_D, "T", "T x", "return x - floor(x);"),
    "inversesqrt.d": (_D, "T", "T x", "return T(1.0) / sqrt(x);"),
    "degrees.d": (
        _D,
        "T",
        "T x",
        f"return x * {_double(0x404CA5DC, 0x1A63C1F8)};",
    ),
    "radians.d": (
        _D,
        "T",
        "T x",
        f"return x * {_double(0x3F91DF46, 0xA2529D39)};",
    ),
    "mod.d": (_D, "T", "T x, T y", "return x - y * floor(x / y);"),
    "mix.d": (_D, "T", "T x, T y, T a", "return x * (T(1.0) - a) + y * a;"),
    "step.d": (_D, "T", "T edge, T x", "return x < edge ? T(0.0) : T(1.0);"),
    "smoothstep.d": (
        _D,
        "T",
        "T low, T high, T x",
        "T t = clamp((x - low) / (high - low), T(0.0), T(1.0));\n    return t * t * (T(3.0) - T(2.0) * t);",
    ),
    "isnan.d": (
        _D,
        "B",
        "T x",
        f"{_WORDS}return high > 0x7FF00000u || (high == 0x7FF00000u && words.x != 0u);",
    ),
    "isinf.d": (
        _D,
        "B",
        "T x",
        f"{_WORDS}return high == 0x7FF00000u && words.x == 0u;",
    ),
    "isfinite.d": (
        _D,
        "B",
        "T x",
        "return (unpackDouble2x32(x).y & 0x7FF00000u) != 0x7FF00000u;",
    ),
    "signbit.d": (_D, "B", "T x", "return (unpackDouble2x32(x).y >> 31u) != 0u;"),
    "ldexp.d": (_D, "T", "T x, I exponent", _LDEXP),
    "frexp.d": (_D, "T", "T x, out I exponent", _FREXP),
    "modf.d": (_D, "T", "T x, out T whole", _MODF),
    "logb.d": (_D, "T", "T x", _LOGB),
}

# Function of whole vectors -> its parameters (``V`` the vector, ``T`` its component), its result and its body, in
# which ``$dot(a, b)`` stands for the sum of the products.
DOUBLE_GEOMETRY = {
    "dot.d": ("V a, V b", "T", "return $dot(a, b);"),
    "length.d": ("V a", "T", "return sqrt($dot(a, a));"),
    "distance.d": ("V a, V b", "T", "V d = a - b;\n    return sqrt($dot(d, d));"),
    "normalize.d": ("V a", "V", "return a / sqrt($dot(a, a));"),
    "reflect.d": ("V i, V n", "V", "return i - T(2.0) * $dot(n, i) * n;"),
    "refract.d": (
        "V i, V n, T eta",
        "V",
        "T d = $dot(n, i);\n    T k = T(1.0) - eta * eta * (T(1.0) - d * d);\n"
        "    if (k < T(0.0)) {\n        return V(0.0);\n    }\n    return eta * i - (eta * d + sqrt(k)) * n;",
    ),
    "faceforward.d": (
        "V n, V i, V reference",
        "V",
        "if ($dot(reference, i) < T(0.0)) {\n        return n;\n    }\n    return -n;",
    ),
    "cross.d": (
        "V a, V b",
        "V",
        "return V(a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - b.x * a.y);",
    ),
}

# The functions that HLSL declares for ``float`` only. The HLSL generator has its own ``frexp`` and ``modf``.
HLSL_DOUBLES = frozenset(
    {*DOUBLE_COMPONENTS, *DOUBLE_GEOMETRY}
    - {"signbit.d", "logb.d", "frexp.d", "modf.d"}
)


def double_geometry(name, lanes, prefix):
    """The helper of the vector function ``name`` for ``lanes`` components: its name and its CrossGL text."""
    parameters, result, body = DOUBLE_GEOMETRY[name]
    helper = f"{prefix}{name[:-2]}_f64_v{lanes}"
    vector = "double" if lanes == 1 else f"dvec{lanes}"

    def product(match):
        left, right = match[1], match[2]
        if lanes == 1:
            return f"({left} * {right})"
        terms = (f"{left}.{lane} * {right}.{lane}" for lane in _LANES[:lanes])
        return f"({' + '.join(terms)})"

    text = f"{result} {helper}({parameters}) {{\n    {body}\n}}"
    text = re.sub(r"\$dot\((\w+), (\w+)\)", product, text)
    text = re.sub(r"\bV\b", vector, re.sub(r"\bT\b", "double", text))
    return helper, text
