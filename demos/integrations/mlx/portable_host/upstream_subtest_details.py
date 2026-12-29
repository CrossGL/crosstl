"""Bounded replay details from the subtest paired with a worker exception."""

import unittest
from types import ModuleType, SimpleNamespace

_DIMENSIONS = frozenset(
    "B C D K L M N O T_q T_kv N_kv qsl ksl qL kL q_heads kv_heads "
    "n_q_heads n_kv_heads head_dim offset axis batch stride groups bits group_size".split()
)
_DTYPES = (
    "bool_ float16 bfloat16 float32 float64 complex64 "
    "int8 int16 int32 int64 uint8 uint16 uint32 uint64"
).split()


def _integer(value):
    return type(value) is int and -(2**31) <= value < 2**31


def _safe(name, value):
    """Use only known parameters and exact built-in types, also after a JSON reload."""
    if type(name) is not str or len(name) > 16:
        return False
    if name in _DIMENSIONS:
        return _integer(value)
    if name in ("transpose", "keepdims", "sinks", "active"):
        return type(value) is bool
    if name == "mask":
        return value is None or (
            type(value) is str and value in ("additive", "causal", "bool")
        )
    if name == "dtype":
        return type(value) is str and value in _DTYPES
    if name in ("shape", "shape_a", "shape_b", "in_shape"):
        return (
            (type(value) is tuple or type(value) is list)
            and len(value) <= 8
            and all(_integer(n) for n in value)
        )
    return False


def _describe(fields):
    if type(fields) is not dict or not 1 <= len(fields) <= 12:
        return ""
    parts = []
    for key, value in fields.items():
        if not _safe(key, value):
            return ""
        if key == "dtype":
            value = f"mlx.core.{value}"
        parts.append(f"{key}={value}")
    text = ", ".join(parts)
    return text if len(text) <= 180 else ""


def capture(failures, mx):
    """Keep consecutive cases in diagnostic order. Never promote a later case to first."""
    cases = []
    exports = vars(mx) if type(mx) in (ModuleType, SimpleNamespace) else {}
    for test, _ in failures[:2]:
        # Plain TestCase instances may have their own unrelated params attribute.
        if type(test) is not getattr(unittest.case, "_SubTest", None):
            break
        params = getattr(test, "params", None)
        if not params or len(params) > 16:
            break
        fields = {}
        for key, value in params.items():
            if type(key) is str and key == "dtype":
                # A dtype's spelling is trustworthy only when the live module
                # identifies the exact object. Never stringify a test parameter.
                names = [
                    name
                    for name in _DTYPES
                    if value is not None and exports.get(name) is value
                ]
                if len(names) != 1:
                    continue
                value = names[0]
            if _safe(key, value):
                fields[key] = list(value) if type(value) in (tuple, list) else value
        if not _describe(fields):
            break
        cases.append(fields)
    return cases


def summary(item):
    """Report the exception's own parameters separately from a second failure."""
    cases = item.get("failedSubtests")
    count = item.get("errors") or item.get("failures")
    if (
        type(cases) is not list
        or type(count) is not int
        or not 1 <= len(cases) <= min(2, count)
    ):
        return ""
    text = ""
    for label, fields in zip(("Failed subtest", "Next failed subtest"), cases):
        if not (description := _describe(fields)):
            break
        text += f" {label} ({description})."
    return text
