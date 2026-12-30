"""Read back glam's fixed-size arrays and all the columns of its matrix results."""

from __future__ import annotations

from itertools import product
from math import prod

from .dialect import ProbeError
from .model import Feature, Type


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


def matrix_result(feature: Feature, limit: int) -> bool:
    """Square glam matrix results that fit the 16-word window, including vec3 padding."""
    if (
        feature.language != "rust"
        or feature.group not in {"mat2", "mat3", "mat4", "dmat2", "dmat3", "dmat4"}
        or feature.category != "function"
        or feature.stage != "compute"
        or feature.target
        or feature.extension
        or not feature.signature
    ):
        return False
    result = feature.signature.result
    if (
        (feature.counterpart and feature.counterpart.result != result)
        or result.scalar not in {"float", "double"}
        or result.count
        or result.shape not in {(2, 2), (3, 3), (4, 4)}
    ):
        return False
    columns, rows = result.shape
    if columns * (4 if rows == 3 else rows) > limit:
        raise ProbeError(f"matrix result exceeds {limit} words per invocation")
    return True


def matrix_stores(dialect, arguments, signature, call, baseline):
    """Keep every column in its own vector, with the same element type as the baseline."""
    kind = signature.result
    columns, rows = kind.shape
    vector = Type("float", (rows,))
    lines = [] if baseline else [dialect.declare(kind, "r", call)]
    for column in range(columns):
        index = f"i * {columns} + {column}"
        if baseline:
            # Match each address and the Rust vec3 padding read. Building a
            # whole vector here would subtract the work of a transpose.
            padding = rows == 3 and dialect.language == "rust"
            value = f"outp[{index}].w" if padding else "0.0"
            lines.append(f"outp[{index}].x = {value};")
            continue
        value = dialect.part("r", column)
        if kind.scalar == "double":
            # Keep the existing float-buffer conversion for DMat results.
            value = dialect.cast(vector, value)
        stored = dialect.stored(vector, value, index=index)
        lines.append(f"outp[{index}] = {stored};")
    return vector, lines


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
