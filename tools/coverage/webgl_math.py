"""Bounded, nonconstant vec3 samples for the WebGL highp math probes."""

import math

_UNARY = {
    name: getattr(math, name)
    for name in (
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atanh",
        "cos",
        "cosh",
        "degrees",
        "exp",
        "log",
        "log2",
        "radians",
        "sin",
        "sinh",
        "tan",
        "tanh",
    )
}
_UNARY.update(exp2=lambda x: 2**x, inversesqrt=lambda x: 1 / math.sqrt(x))
_BINARY = {"atan": math.atan2, "pow": math.pow}
# GLSL leaves the precision of the trigonometric functions undefined, and drivers
# approximate them by polynomials. Mesa's `asin` is off by up to 0.04 % on these
# samples, and 2**-11 allows 0.05 %.
_TOLERANCES = {
    **dict.fromkeys(("asin", "atan"), 2**-11),
    **dict.fromkeys(("acos", "cos", "sin", "tan"), 2**-12),
}
UNARY = frozenset(_UNARY.keys() | {"normalize"})
BINARY = frozenset(_BINARY)
NAMES = UNARY | BINARY


def _draw(name, k):
    # Dyadic inputs omit zero, singularities and axes. Each argument takes
    # both signs on all lanes unless its domain requires positive values.
    def component(index):
        return ((index % 16) * 2 - 15) / 16

    a = tuple(component(k + j) for j in (0, 5, 11))
    if name == "normalize":
        length = math.sqrt(sum(x * x for x in a))
        return a, tuple(x / length for x in a)
    if name in {"inversesqrt", "log", "log2", "pow"}:
        a = tuple(1 + x for x in a)
    elif name == "acosh":
        a = tuple(2 + x for x in a)
    elif name == "radians":
        a = tuple(120 * x for x in a)
    if name in _BINARY:
        b = tuple(2 * component(5 * k + j) for j in (7, 14, 1))
        return a + b, tuple(map(_BINARY[name], a, b))
    return a, tuple(map(_UNARY[name], a))


def values(k):
    draws = {}
    for name in sorted(NAMES):
        samples, pixel = _draw(name, k)
        draws[name] = samples, (*pixel, 3)
    return draws


def native_difference(name, values, expected):
    """Locate the first component outside the native reference envelope."""
    # All arithmetic references are finite and nonzero. Apply these bounds only
    # to the native probe and keep the fourth channel exact.
    tolerance = _TOLERANCES.get(name) or 2**-19
    for i, (value, reference) in enumerate(zip(values, expected)):
        bound = 0 if i % 4 == 3 else abs(reference) * tolerance
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or abs(value - reference) > bound
        ):
            return i
    return None


def checked_original(name, expected, browser, original):
    """Return the exact EGL reference with its evidence, or why it cannot be used."""
    if not isinstance(original, list) or len(original) != len(expected):
        return None, "incomplete same-device WebGL readback"
    for values, reference, role in (
        (original, expected, "host arithmetic"),
        (original, browser, "the browser"),
        (browser, original, "the original shader on GL"),
    ):
        slot = native_difference(name, values, reference)
        if slot is not None:
            return None, (
                f"{name} native comparison exceeded its bound against {role} at "
                f"component {slot} ({values[slot]} versus {reference[slot]})"
            )
    differences = sum(x != y for x, y in zip(browser, original))
    return original, (
        f"The unchanged WebGL shader on the GL target differed from Chromium at "
        f"{differences} of {len(browser)} components within the native bounds. "
        "The GL readback is the exact reference."
    )
