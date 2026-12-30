"""OpenCL integer promotions with a 32-bit input and float result on both devices."""

from __future__ import annotations

from math import isqrt

from .model import Feature

PROMOTION = "integer-promotion"
NAMES = {"int8", "uint8", "int16", "uint16", PROMOTION}


def accepts(feature):
    name = feature.name
    if name == PROMOTION:
        return feature == Feature("opencl", "operator", name, None, "OpSConvert OpIMul")
    if name not in NAMES:
        return False
    capability = "Capability.Int16" if name.endswith("16") else "Capability.Int8"
    return feature == Feature("opencl", "type", name, None, capability)


def samples(name):
    """Inputs fit the declared type. Even ushort promotes to signed int before multiplying."""
    import numpy as np

    from . import execution

    if name not in NAMES:
        raise ValueError(name)
    bits = 16 if name.endswith("16") else 8
    modulus = 1 << bits
    low = 0 if name.startswith("u") else -(modulus // 2)
    # 46340 is the largest positive integer whose square fits in int32.
    high = min(low + modulus - 1, 46340)
    i = np.arange(execution.THREADS + execution.SPAN, dtype=np.int32)
    values = (i * 7853) % (high - low + 1) + low
    # First square outside the result type. Include the neighboring value
    # and both endpoints of the safe multiplication domain.
    first = isqrt(low + modulus - 1) + 1
    values[:8] = [first, first - 1, first + 1, 0, 1, low, low + 1, high]
    squares = values[: execution.THREADS].astype(np.int64) ** 2
    if name != PROMOTION:
        # The type probes explicitly convert the promoted product back
        # before writing. The promotion probe writes the full square.
        squares = (squares - low) % modulus + low
    return values, squares.astype(np.float32).view(np.uint32)
