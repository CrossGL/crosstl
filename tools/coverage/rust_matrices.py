"""Exact host values for the glam Mat4 probes that only move words or change signs."""

from __future__ import annotations

from .model import Param, Signature, Type

_VEC3 = Param(Type("float", (3,)))
_VEC4 = Param(Type("float", (4,)))
_MAT3 = Param(Type("float", (3, 3)))
_MAT4 = Type("float", (4, 4))
_ARRAY = Param(Type("float", count=16), "address")
_SLICE = Param(Type("float"), "buffer")
_METHODS = {
    "from_cols": (_VEC4,) * 4,
    "from_rows": (_VEC4,) * 4,
    "from_cols_array": (_ARRAY,),
    "from_rows_array": (_ARRAY,),
    "from_cols_array_2d": (Param(Type.other("[[f32; 4]; 4]"), "address"),),
    "from_cols_slice": (_SLICE,),
    "from_rows_slice": (_SLICE,),
    "from_translation": (_VEC3,),
    "from_scale": (_VEC3,),
    "from_diagonal": (_VEC4,),
    "from_mat3": (_MAT3,),
    "from_mat3_translation": (_MAT3, _VEC3),
    "transpose": (Param(_MAT4),),
    "abs": (Param(_MAT4),),
}
CHECKED = frozenset(f"Mat4::{method}" for method in _METHODS)


def operation(result):
    """Only a native Rust method with its original parameters and return type."""
    f = result.feature
    if (
        f.language != "rust"
        or f.group != "mat4"
        or f.category != "function"
        or f.stage != "compute"
        or f.target
        or f.extension
        or result.reference
    ):
        return None
    owner, _, method = f.name.partition("::")
    params = _METHODS.get(method)
    spelling = f".{method}" if method in {"abs", "transpose"} else f.name
    if (
        owner == "Mat4"
        and params is not None
        and f.spelling == spelling
        and f.signature == Signature(_MAT4, params)
        and (not f.counterpart or f.counterpart.result == _MAT4)
    ):
        return method
    return None


def reference(method, names, data, threads, words, unwritten):
    """Expected column-major words of the actual inputs to all invocations."""
    import numpy as np

    if (
        method not in _METHODS
        or names != ("fin",)
        or len(data) != 1
        or threads < 1
        or words < 16
    ):
        return None
    source = data[0]
    if source.dtype != np.float32 or source.ndim != 1 or len(source) < threads + 15:
        return None
    active = threads * 16
    expected = np.full(threads * words, unwritten, np.uint32)
    columns = expected[:active].view(np.float32).reshape(threads, 4, 4)
    # The slice methods take the entire buffer. The other probes construct
    # lane i's arguments from successive inputs starting at fin[i].
    offset = np.arange(threads)
    if method.endswith("_slice"):
        offset.fill(0)
    inputs = source[offset[:, None] + np.arange(16)]
    if not np.isfinite(inputs).all():
        return None
    if method in {
        "from_scale",
        "from_diagonal",
        "from_translation",
        "from_mat3",
        "from_mat3_translation",
    }:
        columns[:] = np.eye(4, dtype=np.float32)
        if method in {"from_scale", "from_diagonal"}:
            axes = np.arange(3 if method == "from_scale" else 4)
            columns[:, axes, axes] = inputs[:, axes]
        if method.startswith("from_mat3"):
            columns[:, :3, :3] = inputs[:, :9].reshape(threads, 3, 3)
        if method.endswith("_translation"):
            start = 9 if method == "from_mat3_translation" else 0
            columns[:, 3, :3] = inputs[:, start : start + 3]
    else:
        values = inputs.reshape(threads, 4, 4)
        if method == "transpose" or method.startswith("from_rows"):
            values = values.swapaxes(1, 2)
        if method == "abs":
            values = np.abs(values)
        columns[:] = values
    return expected, f"Mat4::{method}", active, "all four columns"
