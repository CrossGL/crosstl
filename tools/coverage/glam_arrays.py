"""glam's fixed-size float array results, including nested column arrays."""

from __future__ import annotations

from itertools import product
from math import prod

from .dialect import ProbeError
from .model import Type


def _initializer(items) -> str:
    # Escape the initializer braces for CrossGL.call, which substitutes the receiver for {0}.
    return "{{" + ", ".join(items) + "}}"


def vector(axes: str) -> str:
    return _initializer(f"{{0}}.{c}" for c in axes)


def matrix(*, rows: bool = False, nested: bool = False) -> str:
    parts = [
        [f"{{0}}[{j}][{i}]" if rows else f"{{0}}[{i}][{j}]" for j in range(4)]
        for i in range(4)
    ]
    if nested:
        return _initializer(_initializer(column) for column in parts)
    return _initializer(element for part in parts for element in part)


def dimensions(result: Type, limit: int) -> tuple[int, ...]:
    """Keep complete float arrays within the per-invocation readback budget."""
    shape: tuple[int, ...]
    if result.opaque == "[[f32; 4]; 4]":
        shape = (4, 4)
    elif result.scalar == "float" and not result.shape and result.count > 0:
        shape = (result.count,)
    else:
        return ()
    if prod(shape) > limit:
        raise ProbeError(f"float array result exceeds {limit} words per invocation")
    return shape


def stores(language: str, shape: tuple[int, ...], call: str) -> tuple[Type, list[str]]:
    """Declare a real array in each language, then write it in memory order to disjoint output ranges."""
    if language == "rust":
        kind = "f32"
        for n in reversed(shape):
            kind = f"[{kind}; {n}]"
        declare = f"let r: {kind} = {call};"
    else:
        suffix = "".join(f"[{n}]" for n in shape)
        declare = f"float r{suffix} = {call};"
    width = prod(shape)
    lines = [declare]
    for i, indices in enumerate(product(*(range(n) for n in shape))):
        path = "".join(f"[{n}]" for n in indices)
        lines.append(f"outp[i * {width} + {i}] = r{path};")
    return Type("float"), lines
