"""Read scalar OpenCL math return values alongside their out parameters."""

from __future__ import annotations

from .model import Param, Signature, Type

_FLOAT = Type("float")
_SIGNATURES = {
    name: Signature(
        _FLOAT,
        (Param(_FLOAT),) * (2 if name == "remquo" else 1)
        + (Param(Type(second), "out"),),
    )
    for name, second in (
        ("fract", "float"),
        ("lgamma_r", "int"),
        ("remquo", "int"),
        ("sincos", "float"),
    )
}
MISMATCH = "native OpenCL math results differ from the expected pair"


def checked(name, group):
    return group == "math" and isinstance(name, str) and name in _SIGNATURES


def accepts(feature):
    return (
        feature.language == "opencl"
        and feature.category == "function"
        and feature.stage == "compute"
        and checked(feature.name, feature.group)
        and feature.crossgl == feature.name
        and not (
            feature.spelling
            or feature.target
            or feature.counterpart
            or feature.extension
        )
        and feature.signature == _SIGNATURES[feature.name]
    )


def prepare(name, values, threads):
    """Keep the random math inputs, with a prefix that exercises both signs."""
    import math

    import numpy as np

    # Negative nonintegers avoid poles of gamma. No remquo divisor is zero and
    # all quotients fit in the low seven bits guaranteed by OpenCL.
    seeds = (-3.5, -2.25, -1.5, 1.25, -0.375, -0.125, 0.25, 0.875, 1.5, 2.75, 3.25)
    values[: len(seeds)] = seeds
    x = values[:threads].astype(np.float64)
    if name == "fract":
        second = np.floor(x)
        first = x - second
    elif name == "lgamma_r":
        first = np.array([math.lgamma(v) for v in x])
        second = np.where((x < 0) & (np.floor(x) % 2 == 1), -1, 1)
    elif name == "remquo":
        y = values[1 : threads + 1].astype(np.float64)
        second = np.rint(x / y)
        first = x - second * y
    elif name == "sincos":
        first, second = np.sin(x), np.cos(x)
    else:
        raise ValueError(name)
    return np.column_stack((first, second)).astype(np.float32).ravel()


def native_difference(name, words, expected, unwritten, tolerance):
    """Only sine, cosine and log gamma have an approximate native result."""
    import numpy as np

    if words.dtype != np.uint32 or words.shape != expected.shape:
        return MISMATCH
    margin = np.zeros(len(expected))
    if name == "sincos":
        margin[:] = tolerance
    elif name == "lgamma_r":
        margin[::2] = tolerance
    actual = words.view(np.float32)
    wrong = (
        (words == unwritten)
        | ~np.isfinite(actual)
        | ~np.isfinite(expected)
        | (np.abs(actual.astype(np.float64) - expected) > margin)
    )
    if not wrong.any():
        return ""
    i = int(np.argmax(wrong))
    return (
        f"{MISMATCH}\nNative word {i} is {int(words[i]):#010x}, "
        f"expected {float(expected[i]):.9g} within {margin[i]:.3g}."
    )
