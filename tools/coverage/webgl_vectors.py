"""WebGL function cases with observable vector results."""

import math
import operator
from functools import lru_cache

from . import webgl_encoding, webgl_math
from .model import Param, Signature, Type

DERIVATIVES = {"dFdx", "dFdy", "fwidth"}

_COMPARE = {
    "equal": operator.eq,
    "notEqual": operator.ne,
    "lessThan": operator.lt,
    "lessThanEqual": operator.le,
    "greaterThan": operator.gt,
    "greaterThanEqual": operator.ge,
}


def _signature(result, *inputs):
    return Signature(result, tuple(Param(t) for t in inputs))


# A newly selected overload can read different offsets or write a different
# number of components. Keep the unprojected probe until it has its own cases.
_F = Type("float")
_I3 = Type("int", (3,))
_U = Type("uint")
_U3 = Type("uint", (3,))
_V2 = Type("float", (2,))
_V3 = Type("float", (3,))
_B3 = Type("bool", (3,))
_M2 = Type("float", (2, 2))
_OVERLOADS = {
    _signature(_I3, _V3): {"floatBitsToInt"},
    _signature(_U3, _V3): {"floatBitsToUint"},
    _signature(_V3, _I3): {"intBitsToFloat"},
    _signature(_V3, _U3): {"uintBitsToFloat"},
    _signature(_B3, _V3): {"isinf", "isnan"},
    _signature(_U, _V2): {"packHalf2x16", "packUnorm2x16", "packSnorm2x16"},
    _signature(_V2, _U): {"unpackHalf2x16", "unpackUnorm2x16", "unpackSnorm2x16"},
    _signature(_V3, _V3): (
        {
            "abs",
            "ceil",
            "floor",
            "fract",
            "dFdx",
            "dFdy",
            "fwidth",
            "round",
            "roundEven",
            "sign",
            "sqrt",
            "trunc",
        }
        | webgl_math.UNARY
    ),
    _signature(Type("bool"), _B3): {"all", "any"},
    _signature(_B3, _B3): {"not"},
    _signature(_B3, _V3, _V3): set(_COMPARE),
    _signature(_V3, _V3, _F, _F): {"clamp"},
    _signature(_V3, _V3, _V3): {"cross", "reflect", "step"} | webgl_math.BINARY,
    _signature(_F, _M2): {"determinant"},
    _signature(_F, _V3, _V3): {"distance", "dot"},
    _signature(_V3, _V3, _V3, _V3): {"faceforward", "smoothstep"},
    _signature(_M2, _M2): {"inverse", "transpose"},
    _signature(_F, _V3): {"length"},
    _signature(_M2, _M2, _M2): {"matrixCompMult"},
    _signature(_V3, _V3, _F): {"min", "max", "mod"},
    _signature(_V3, _V3, _V3, _F): {"mix", "refract"},
    Signature(_V3, (Param(_V3), Param(_V3, "out"))): {"modf"},
    _signature(_M2, _V2, _V2): {"outerProduct"},
}


def projection(feature, *, pair=False):
    if feature.counterpart or feature.name not in _OVERLOADS.get(feature.signature, ()):
        return ""
    if pair and feature.name in DERIVATIVES:
        # The compiler may fold a uniform derivative to zero. Keep the
        # original input observable independently of the derivative.
        return "vec4(outp[0], a0.x)"
    result = feature.signature.result
    if result in {_I3, _U3}:
        return webgl_encoding.integer_color()
    if result == _U:
        return "vec4(float(outp[0] & 65535u), float(outp[0] >> 16u), 2.0, 3.0)"
    if result == _V2:
        return "vec4(outp[0], 2.0, 3.0)"
    if result == _B3:
        # The standard function probe only stores the first boolean.
        if pair:
            # A conditional here can inject a helper into the translation.
            # Keep the companion identical apart from its color assignment.
            return "vec4(float(outp[0]), float(r.y), float(r.z), 3.0)"
        return "vec4(float(outp[0]), r.y ? 1.0 : 0.0, r.z ? 1.0 : 0.0, 3.0)"
    if not result.shape:
        return "vec4(float(outp[0]), 1.0, 2.0, 3.0)"
    if result == _M2:
        return "vec4(outp[0], r[1])"
    if feature.name == "modf":
        # Signed integer parts in [-4,4] fit in separate base-16 places.
        return "vec4(outp[0], dot(a1, vec3(1.0, 16.0, 256.0)))"
    return "vec4(outp[0], 3.0)"


def _matrices(k):
    # Column-major inputs. Two shears give a matrix of determinant one,
    # so all four elements of its inverse are exactly representable.
    x, y = k % 4 - 2, k // 4 - 2
    a, b, c, d = 1 + x * y, y, x, 1
    if k % 2:
        a, d = d, a
    left = (a, b, c, d)
    right = (x - 1, y + 2, x + 1, y - 1)
    e, f, g, h = right
    return {
        "inverse": (left, (d, -b, -c, a)),
        "transpose": (left, (a, c, b, d)),
        "matrixCompMult": (left + right, (a * e, b * f, c * g, d * h)),
        "determinant": (right, (e * h - f * g, 1, 2, 3)),
        "outerProduct": (right, (e * g, f * g, e * h, f * h)),
    }


def _geometry(k, a, b):
    # Rotate an integer 3-4-5 triangle across the three planes.
    scale = (k % 5 + 1) * 0.5
    delta = (3 * scale, -4 * scale, 0)
    j = k % 3
    delta = delta[j:] + delta[:j]
    other = tuple(x + y for x, y in zip(a, delta))
    # Alternating axis normals exercise positive, negative and zero dot
    # products. Refraction with eta > 1 includes total internal reflection.
    axis = tuple(float(i == j) for i in range(3))
    incident = tuple(
        (1 if k % 2 else -1) * float(i == (j + (k // 3) % 2) % 3) for i in range(3)
    )
    face = tuple(x if b[j] < 0 else -x for x in a)
    reflected = tuple(-x if i == j else x for i, x in enumerate(a))
    refracted = tuple(-x for x in axis) if incident[j] else (0, 0, 0)
    x, y, z = a
    u, v, w = b
    return {
        "dot": (a + b, (x * u + y * v + z * w, 1, 2, 3)),
        "cross": (a + b, (y * w - z * v, z * u - x * w, x * v - y * u, 3)),
        "length": (delta, (scale * 5, 1, 2, 3)),
        "distance": (a + other, (scale * 5, 1, 2, 3)),
        "faceforward": (a + b + axis, (*face, 3)),
        "reflect": (a + axis, (*reflected, 3)),
        "refract": (incident + axis + (1.5,), (*refracted, 3)),
    }


def gradient(argument):
    return f"{argument} * gl_FragCoord.x + {argument}.yzx * vec3(-2.0, 0.5, 4.0) * gl_FragCoord.y"


def derivative_pixels(name, *, uniform):
    samples, values = cases()[name]
    pixels = []
    for i, sample in enumerate(samples):
        xyz = (0, 0, 0) if uniform else values[4 * i : 4 * i + 3]
        pixels.extend((*xyz, sample[0]))
    return pixels


def _derivatives(a):
    # At pixel centers every component and both finite differences are exact.
    dx = tuple(x + 0.25 for x in a)
    dy = (-2 * dx[1], 0.5 * dx[2], 4 * dx[0])
    width = tuple(abs(x) + abs(y) for x, y in zip(dx, dy))
    return {"dFdx": (dx, (*dx, 3)), "dFdy": (dx, (*dy, 3)), "fwidth": (dx, (*width, 3))}


def _vectors(k):
    a = tuple(((5 * k + j) % 16 - 8) * 0.5 for j in (0, 3, 6))
    b = tuple(
        x if (k + j) % 4 == 0 else ((7 * k + 3 * j) % 16 - 8) * 0.5
        for j, x in enumerate(a)
    )
    data = {
        **webgl_math.values(k),
        **webgl_encoding.values(k),
        **_derivatives(a),
        **_matrices(k),
        **_geometry(k, a, b),
    }
    for name, compare in _COMPARE.items():
        data[name] = a + b, (*map(compare, a, b), 3)
    bits = tuple(x > 0 for x in a)
    data["all"] = a, (all(bits), 1, 2, 3)
    data["any"] = a, (any(bits), 1, 2, 3)
    data["not"] = a, (*map(operator.not_, bits), 3)
    for name, fn in {
        "abs": abs,
        "sign": lambda x: (x > 0) - (x < 0),
        "trunc": math.trunc,
        "ceil": math.ceil,
        "floor": math.floor,
        "fract": lambda x: x - math.floor(x),
        "roundEven": round,
    }.items():
        data[name] = a, (*map(fn, a), 3)
    # GLSL leaves the direction of round() on a half-integer open.
    quarters = tuple(x + 0.25 for x in a)
    data["round"] = quarters, (*map(round, quarters), 3)
    roots = tuple(abs(x) for x in a)
    data["sqrt"] = tuple(x * x for x in roots), (*roots, 3)
    fractions = tuple(x - int(x) for x in a)
    whole = sum(int(x) * 16**i for i, x in enumerate(a))
    data["modf"] = a, (*fractions, whole)
    t = (k % 5) * 0.25
    data["mix"] = a + b + (t,), (*(x + t * (y - x) for x, y in zip(a, b)), 3)
    data["step"] = a + b, (*(int(y >= x) for x, y in zip(a, b)), 3)
    for name, fn in (("min", min), ("max", max)):
        data[name] = a + (b[0],), (*(fn(x, b[0]) for x in a), 3)
    data["mod"] = a + (2,), (*(x % 2 for x in a), 3)
    clamped = tuple(min(1, max(-1, x)) for x in a)
    data["clamp"] = a + (-1, 1), (*clamped, 3)
    unit = tuple(0.5 * x + 0.5 for x in clamped)
    data["smoothstep"] = (-1,) * 3 + (1,) * 3 + a, (
        *(x * x * (3 - 2 * x) for x in unit),
        3,
    )
    return data


@lru_cache(maxsize=1)
def cases():
    """Per draw, the leading elements of fin and the four expected channels."""
    rows = [_vectors(k) for k in range(16)]
    return {
        name: (
            [row[name][0] for row in rows],
            [float(v) for row in rows for v in row[name][1]],
        )
        for name in rows[0]
    }
