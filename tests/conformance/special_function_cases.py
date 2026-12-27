"""Inputs and reference of the special functions of C that no shading language has."""

import math

import numpy as np

__all__ = ["special_function_inputs", "special_function_reference"]

THREADS = 64


def special_function_inputs():
    """Two operands a thread: values about zero, about the poles of ``tgamma`` and as far as the results reach."""
    random = np.random.default_rng(23)
    first = np.concatenate(
        [
            [0.5, -0.5, 1.0, 1.5, -1.5, 2.0, 3.0, 0.25],
            random.uniform(-1, 1, 20),
            random.uniform(-6, 9, 24),
            random.uniform(9, 34, 12),
        ]
    )
    second = np.concatenate([random.uniform(0.1, 3, 32), random.uniform(-20, -0.5, 32)])
    return np.concatenate([first, second]).astype(np.float32)


def _tanpi(x):
    """``tan(pi * x)``: exact at the multiples of a half, with the signs of C23 F.10.1.13."""
    nearest = round(x)
    rest = x - nearest
    if rest == 0:
        return math.copysign(0.0, x) * (-1.0 if nearest % 2 else 1.0)
    if abs(rest) == 0.5:
        return math.inf if math.floor(x) % 2 == 0 else -math.inf
    if abs(rest) <= 0.25:
        return math.tan(math.pi * rest)
    return math.copysign(1 / math.tan(math.pi * (0.5 - abs(rest))), rest)


def special_function_reference(inputs):
    values = [float(value) for value in inputs]
    out = []
    for x, y in zip(values[:THREADS], values[THREADS:]):
        out += [math.copysign(abs(x) ** (1 / 3), x), math.expm1(x)]
        out += [math.log1p(abs(x)), math.erf(x), math.erfc(x)]
        # The sum rounds to binary32 first.
        out += [math.lgamma(np.float32(abs(x) + 3.0)), math.gamma(x)]
        out += [math.hypot(x, y), math.remainder(x, y), _tanpi(x)]
        out += [math.expm1(x), math.expm1(y)]
        part = float(np.float32(x) / np.float32(40.0))
        out += [math.asin(part) / math.pi, math.acos(part) / math.pi]
        out += [math.atan(x) / math.pi, math.atan2(x, y) / math.pi]
    return np.array(out, np.float32)
