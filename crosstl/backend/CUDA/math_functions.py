"""CUDA's math and bit functions that CrossGL has no function for, as CUDA source.

Each entry defines a function of the CUDA Math API with the arithmetic of the ones that every target has
(:mod:`.library_functions` reads it with the program). The accuracy stays near the one CUDA documents for the function
("Mathematical Functions Appendix" of the CUDA C++ Programming Guide):

- the vector norms scale their operands by a power of two when a square could leave the range of the type, and an
  infinite operand gives infinity even beside a NaN, as ``hypot`` does;
- ``erfinvf`` is M. Giles' single-precision approximation ("Approximating the erfinv function", GPU Computing Gems, 2012).
  ``erfcinvf`` adds a polynomial for arguments below 1.2e-7, which that approximation does not reach;
- ``erfcxf`` is a polynomial in ``(x - 2) / (x + 2)``, and ``normcdff`` and
  ``normcdf`` correct ``erfc`` for the rounding of its argument;
- ``cyl_bessel_i0f`` and ``cyl_bessel_i1f`` are the approximations 9.8.1 to 9.8.4 of Abramowitz and Stegun;
- ``jnf`` uses the recurrence of the Bessel functions, upwards while the order is below the argument and downwards from a
  higher order (J. Miller's method) otherwise. ``ynf`` uses it upwards, where it is stable;
- ``__mul64hi`` and ``__umul64hi`` call CrossGL's ``mulhi``, with operands of the types that the names give;
- ``__fns`` is the loop that the PTX manual gives for its ``fns`` instruction.
"""

from __future__ import annotations

from .double_functions import DOUBLE_FUNCTIONS

__all__ = ["math_definition"]

_HEAD = "static __device__ {result} {name}({parameters}) {{ {body} }}\n"
# Type -> how far ``jn`` starts above its order, suffix of its literals and functions, 2^a, 2^-a, 2^b and 2^-b that scale small and large operands, and the
# bounds between which squares are safe.
_FLOATS = {
    "float": {
        "S": "f",
        "up": "1.2676506002282294e30f",
        "from_up": "7.888609052210118e-31f",
        "down": "8.470329472543003e-22f",
        "from_down": "1.1805916207174113e21f",
        "small": "8.673617379884035e-19f",
        "large": "1.152921504606847e18f",
        "steps": "40.0f",
    },
    "double": {
        "S": "",
        "up": "4.149515568880993e180",
        "from_up": "2.409919865102884e-181",
        "down": "2.409919865102884e-181",
        "from_down": "4.149515568880993e180",
        "small": "3.054936363499605e-151",
        "large": "3.273390607896142e150",
        "steps": "160.0",
    },
}


def _norm(names, reciprocal=False):
    infinite = " || ".join(f"isinf({name})" for name in names)
    largest = " ".join(
        f"if (fabs{{S}}({name}) > m) m = fabs{{S}}({name});" for name in names
    )
    scaled = " ".join(f"{name} *= s;" for name in names)
    squares = " + ".join(f"{name} * {name}" for name in names)
    if reciprocal:
        infinite_value, value = "0.0{S}", "s / sqrt{S}(" + squares + ")"
    else:
        infinite_value, value = "INFINITY", "sqrt{S}(" + squares + ") * back"
    return (
        f"if ({infinite}) return {infinite_value}; {{T}} m = 0.0{{S}}; {largest} {{T}} s = 1.0{{S}}; {{T}} back = 1.0{{S}}; "
        "if (m > {large}) {{ s = {down}; back = {from_down}; }} "
        "else if (m < {small}) {{ s = {up}; back = {from_up}; }} "
        f"{scaled} return {value};"
    )


def _pointer_norm(reciprocal=False):
    infinite, value = "INFINITY", "sqrt{S}(sum) * back"
    if reciprocal:
        infinite, value = "0.0{S}", "s / sqrt{S}(sum)"
    return (
        "{T} m = 0.0{S}; for (int i = 0; i < dim; i++) {{ "
        f"if (isinf(p[i])) return {infinite}; "
        "if (fabs{S}(p[i]) > m) m = fabs{S}(p[i]); }} {T} s = 1.0{S}; {T} back = 1.0{S}; "
        "if (m > {large}) {{ s = {down}; back = {from_down}; }} "
        "else if (m < {small}) {{ s = {up}; back = {from_up}; }} {T} sum = 0.0{S}; "
        "for (int i = 0; i < dim; i++) {{ {T} v = p[i] * s; sum += v * v; }} "
        f"return {value};"
    )


_THREE = "{T} a, {T} b, {T} c"
_FOUR = "{T} a, {T} b, {T} c, {T} d"
# Name of the single-precision function without its ``f`` -> result, parameters and body, for both precisions.
_BOTH = {
    "scalbn": ("{T}", "{T} x, int n", "return ldexp{S}(x, n);"),
    "scalbln": (
        "{T}",
        "{T} x, long int n",
        "return ldexp{S}(x, (int)(n > 5000 ? 5000 : (n < -5000 ? -5000 : n)));",
    ),
    "norm3d": ("{T}", _THREE, _norm("abc")),
    "norm4d": ("{T}", _FOUR, _norm("abcd")),
    "rnorm3d": ("{T}", _THREE, _norm("abc", True)),
    "rnorm4d": ("{T}", _FOUR, _norm("abcd", True)),
    "rhypot": ("{T}", "{T} a, {T} b", _norm("ab", True)),
    "norm": ("{T}", "int dim, const {T}* p", _pointer_norm()),
    "rnorm": ("{T}", "int dim, const {T}* p", _pointer_norm(True)),
    "jn": (
        "{T}",
        "int n, {T} x",
        # Keep one call site per base order. Drivers often inline both orders, including
        # their argument reductions, even when the caller selects a constant order.
        "if (n < 0) return NAN; {T} ax = fabs{S}(x); "
        "if (n > 1 && (ax == 0.0{S} || isinf(ax))) return 0.0{S}; {T} r; "
        "if (n < 2 || ax > ({T})n) {{ {T} before = 0.0{S}; if (n != 1) before = j0{S}(ax); "
        "if (n == 0) return before; r = j1{S}(n == 1 ? x : ax); if (n == 1) return r; {T} step = 2.0{S} / ax; "
        "for (int i = 1; i < n; i++) {{ {T} next = ({T})i * step * r - before; before = r; r = next; }} }} "
        "else {{ {T} step = 2.0{S} / ax; int top = 2 * ((n + (int)sqrt{S}({steps} * ({T})n)) / 2); bool odd = false; {T} after = 0.0{S}; "
        "{T} value = 1.0{S}; {T} sum = 0.0{S}; r = 0.0{S}; "
        "for (int i = top; i > 0; i--) {{ {T} next = ({T})i * step * value - after; after = value; value = next; "
        "if (fabs{S}(value) > 1e10{S}) {{ value *= 1e-10{S}; after *= 1e-10{S}; r *= 1e-10{S}; sum *= 1e-10{S}; }} "
        "if (odd) sum += value; odd = !odd; if (i == n) r = after; }} "
        "r = r / (2.0{S} * sum - value); }} return (x < 0.0{S} && (n & 1) != 0) ? -r : r;",
    ),
    "yn": (
        "{T}",
        "int n, {T} x",
        "if (n < 0 || x < 0.0{S}) return NAN; if (x == 0.0{S}) return -INFINITY; "
        "{T} before = 0.0{S}; if (n != 1) before = y0{S}(x); if (n == 0) return before; "
        "{T} r = y1{S}(x); if (n == 1) return r; {T} step = 2.0{S} / x; "
        "for (int i = 1; i < n && !isinf(r); i++) {{ {T} next = ({T})i * step * r - before; before = r; r = next; }} "
        "return r;",
    ),
    "lrint": ("long int", "{T} x", "return (long int)rint{S}(x);"),
    "llrint": ("long long int", "{T} x", "return (long long int)rint{S}(x);"),
    "lround": ("long int", "{T} x", "return (long int)round{S}(x);"),
    "llround": ("long long int", "{T} x", "return (long long int)round{S}(x);"),
}


def _horner(variable, coefficients):
    """The polynomial with ``coefficients``, the highest power first, as nested fused operations."""
    text = coefficients[0]
    for coefficient in coefficients[1:]:
        text = f"fmaf({text}, {variable}, {coefficient})"
    return text


_GILES_CENTRE = _horner(
    "w",
    "2.81022636e-08f 3.43273939e-07f -3.5233877e-06f -4.39150654e-06f 0.00021858087f -0.00125372503f -0.00417768164f "
    "0.246640727f 1.50140941f".split(),
)
_GILES_TAIL = _horner(
    "w",
    "-0.000200214257f 0.000100950558f 0.00134934322f -0.00367342844f 0.00573950773f -0.0076224613f 0.00943887047f "
    "1.00167406f 2.83297682f".split(),
)
_FAR_TAIL = _horner(
    "w",
    "-3.22184812e-09f 1.93071674e-08f -5.23939967e-08f 3.17854671e-07f -2.04979756e-06f 7.8580324e-06f 1.61789603e-06f "
    "-0.000515009277f 1.00877547f 6.69249964f".split(),
)
_SCALED_ERFC = _horner(
    "t",
    "6.33695163e-05f 0.000160803611f -0.000357920595f -0.00139570702f 0.00121741078f 0.00868915953f -0.00801896304f "
    "-0.0542119592f 0.164049461f -0.166031092f -0.0927637592f 1.27697837f".split(),
)
_I0_CENTRE = _horner(
    "y",
    "0.0045813f 0.0360768f 0.2659732f 1.2067492f 3.0899424f 3.5156229f 1.0f".split(),
)
_I0_TAIL = _horner(
    "y",
    "0.00392377f -0.01647633f 0.02635537f -0.02057706f 0.00916281f -0.00157565f 0.00225319f 0.01328592f "
    "0.39894228f".split(),
)
_I1_CENTRE = _horner(
    "y",
    "0.00032411f 0.00301532f 0.02658733f 0.15084934f 0.51498869f 0.87890594f 0.5f".split(),
)
_I1_TAIL = _horner(
    "y",
    "-0.00420059f 0.01787654f -0.02895312f 0.02282967f -0.01031555f 0.00163801f -0.00362018f -0.03988024f "
    "0.39894228f".split(),
)


def _modified_bessel(centre, tail, sign):
    # exp(|x|) overflows before the result does, so half of it is multiplied twice.
    return (
        "float ax = fabsf(x); if (ax < 3.75f) { float y = x / 3.75f; y *= y; return "
        f"{centre}; }} float y = 3.75f / ax; float e = expf(0.5f * ax); "
        f"float r = (e / sqrtf(ax)) * ({tail}) * e; return {sign};"
    )


# Name -> result, parameters and body.
_FUNCTIONS = {
    "rcbrtf": ("float", "float x", "return 1.0f / cbrtf(x);"),
    "rcbrt": ("double", "double x", "return 1.0 / cbrt(x);"),
    "erfinvf": (
        "float",
        "float x",
        "float ax = fabsf(x); if (ax >= 1.0f) return ax == 1.0f ? (x < 0.0f ? -INFINITY : INFINITY) : NAN; "
        "float w = -logf((1.0f - ax) * (1.0f + ax)); "
        f"if (w < 5.0f) {{ w -= 2.5f; return ({_GILES_CENTRE}) * x; }} "
        f"w = sqrtf(w) - 3.0f; return ({_GILES_TAIL}) * x;",
    ),
    "erfcinvf": (
        "float",
        "float y",
        "if (!(y > 0.0f && y < 2.0f)) return y == 0.0f ? INFINITY : (y == 2.0f ? -INFINITY : NAN); "
        "float x = 1.0f - y; float w = -logf(y * (2.0f - y)); "
        f"if (w < 5.0f) {{ w -= 2.5f; return ({_GILES_CENTRE}) * x; }} "
        f"if (w < 16.0f) {{ w = sqrtf(w) - 3.0f; return ({_GILES_TAIL}) * x; }} "
        f"w = sqrtf(w) - 6.825f; return ({_FAR_TAIL}) * x;",
    ),
    "normcdfinvf": (
        "float",
        "float p",
        "return -1.41421356f * erfcinvf(2.0f * p);",
    ),
    "normcdff": (
        "float",
        "float x",
        "if (x > 14.5f) return 1.0f; if (x < -14.5f) return 0.0f; float z = x * -0.707106769f; "
        # The low part of x * -0.707106769f must survive targets that split fmaf.
        # Here both factors and z are normal. In units of 2**(exponent(x) - 47)
        # the exact product is the product of two 24-bit significands. Put z in
        # the same units. Its exponent is either that of x or one less, so its
        # hidden bit lies above bit 31. Only the low word of each product matters
        # since the rounding error fits in [-2**23, 2**23].
        # The floats from 2**(exponent(x) - 24) to twice that value have
        # exactly the required spacing. Step from the lower end for a positive
        # error, or back from the upper end for a negative one. Subtracting
        # the starting value recovers the residual without any rounding.
        "float r = erfcf(z); if (z > 1.0f) { "
        "unsigned int xb = __float_as_uint(x); unsigned int zb = __float_as_uint(z); "
        "unsigned int xe = (xb >> 23u) & 255u; "
        "unsigned int product = ((xb & 0x7fffffu) | 0x800000u) * 0xb504f3u; "
        "unsigned int shift = (zb >> 23u) == xe ? 24u : 23u; "
        "unsigned int error = product - (zb << shift); "
        "unsigned int start = (xe - 24u + (error >> 31u)) << 23u; "
        "float delta = __uint_as_float(start + error) - __uint_as_float(start); "
        "float low = delta + x * -1.21016169e-08f; "
        "r -= 2.0f * z * low * r; } return 0.5f * r;",
    ),
    "normcdf": (
        "double",
        "double x",
        "if (x > 38.6) return 1.0; if (x < -38.6) return 0.0; double z = x * -0.7071067811865476; "
        "double low = fma(x, -0.7071067811865476, -z) + x * 4.833646656726457e-17; double r = erfc(z); "
        "if (z > 1.0) r -= 2.0 * z * low * r; return 0.5 * r;",
    ),
    "erfcxf": (
        "float",
        "float x",
        "float ax = fabsf(x); float r; if (isinf(ax)) r = 0.0f; "
        "else { float t = ax > 1e8f ? 1.0f : (ax - 2.0f) / (ax + 2.0f); "
        f"r = ({_SCALED_ERFC}) / (1.0f + 2.0f * ax); if (ax > 1e8f) r = 0.564189584f / ax; }} "
        "if (x < 0.0f) { float s = x * x; float low = isinf(s) ? 0.0f : fmaf(x, x, -s); float e = expf(s); "
        "r = 2.0f * (isinf(e) ? e : fmaf(e, low, e)) - r; } return r;",
    ),
    "cyl_bessel_i0f": (
        "float",
        "float x",
        _modified_bessel(_I0_CENTRE, _I0_TAIL, "r"),
    ),
    "cyl_bessel_i1f": (
        "float",
        "float x",
        _modified_bessel(f"x * ({_I1_CENTRE})", _I1_TAIL, "x < 0.0f ? -r : r"),
    ),
    "__fns": (
        "unsigned int",
        "unsigned int mask, unsigned int base, int offset",
        "int at = (int)base; if (offset == 0) return ((mask >> base) & 1u) != 0u ? base : 0xffffffffu; "
        "int step = offset > 0 ? 1 : -1; int left = offset > 0 ? offset : -offset; "
        "for (; at >= 0 && at < 32; at += step) { if (((mask >> at) & 1u) != 0u) { left -= 1; "
        "if (left == 0) return (unsigned int)at; } } return 0xffffffffu;",
    ),
    "__mul64hi": (
        "long long int",
        "long long int a, long long int b",
        "return mulhi(a, b);",
    ),
    "__umul64hi": (
        "unsigned long long int",
        "unsigned long long int a, unsigned long long int b",
        "return mulhi(a, b);",
    ),
}
_FUNCTIONS.update(DOUBLE_FUNCTIONS)
for _stem, _parts in _BOTH.items():
    for _type, _values in _FLOATS.items():
        _name = _stem + ("f" if _type == "float" else "")
        _FUNCTIONS[_name] = tuple(part.format(T=_type, **_values) for part in _parts)


def math_definition(name):
    """The CUDA source of the math or bit function ``name``, or ``None`` when CrossGL has it or it is unknown."""
    parts = _FUNCTIONS.get(name)
    if parts is None:
        return None
    result, parameters, body = parts
    return _HEAD.format(result=result, name=name, parameters=parameters, body=body)
