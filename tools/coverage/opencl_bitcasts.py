"""Exact 32-bit transfers for the scalar OpenCL C as_type probes."""

from __future__ import annotations

from .model import Param, Signature, Type

MISMATCH = "native as_type result differs from the original word"
_TYPES = {
    "as_float": ("int", "float", "iin"),
    "as_int": ("float", "int", "fin"),
    "as_uint": ("float", "uint", "fin"),
}


def entry(source: str) -> str:
    """These casts need no helper before the checked kernel."""
    return source


def checked(name: str, group: str) -> bool:
    return group == "as-type" and isinstance(name, str) and name in _TYPES


def accepts(feature, layout):
    source, output, buffer = _TYPES[feature.name]
    return (
        feature.category == "function"
        and feature.signature == Signature(Type(output), (Param(Type(source)),))
        and layout == ((buffer,), output)
    )


def prepare(name: str, count: int):
    import numpy as np

    from . import execution

    # Supply both signs and the neighbors of one as raw words. Normal
    # floats with wide exponents exercise bits absent from small integers.
    words = np.resize(execution.inputs("fin").view(np.uint32), count)
    boundary = np.array(
        [0, 0x00800000, 0x7F7FFFFF, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x41234567],
        np.uint32,
    )
    prefix = np.concatenate((boundary, boundary | np.uint32(0x80000000)))
    words[: len(prefix)] = prefix[:count]
    dtype = np.int32 if name == "as_float" else np.float32
    return [words.view(dtype)], words.copy()
