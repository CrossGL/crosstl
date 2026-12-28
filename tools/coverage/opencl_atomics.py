"""One deterministic signed atomic update per OpenCL work-item.

Read the final value of the caller's slot. A load alone cannot demonstrate a
write, a weak exchange may fail spuriously, and flags have a different ABI.
Helper functions and operations on shared slots need a separate launch check.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .model import Type

_FETCH = ("add", "sub", "and", "or", "xor", "min", "max")
_LEGACY = {
    f"{prefix}_{operation}": operation
    for prefix in ("atom", "atomic")
    for operation in (*_FETCH, "xchg", "inc", "dec")
}
_C11 = {
    f"atomic_fetch_{operation}{suffix}": operation
    for operation in _FETCH
    for suffix in ("", "_explicit")
}
_C11.update(
    {
        "atomic_exchange": "xchg",
        "atomic_exchange_explicit": "xchg",
        "atomic_store": "xchg",
        "atomic_store_explicit": "xchg",
        "atomic_init": "xchg",
        "atomic_compare_exchange_strong": "cmpxchg",
    }
)
OPERATIONS = {"atomic": _LEGACY, "c11-atomic": _C11}

# Accept only the scalar loads and direct slot update emitted by these probes.
# A dropped update in the translation remains observable against the preload.
_BODY = re.compile(
    r"(?:    int a[12] = iin\[(?:i \+ [01]u|\(i \+ [01]u\))\];\n){0,2}"
    r"(?:    (atom(?:ic)?_[a-z_]+)\((?:\(volatile __global atomic_int\*\))?&outp\[i\]"
    r"(?:, (?:&?a[12]|\(-(?:a1|1)\)|[01]|memory_order_relaxed|memory_scope_device))*\);\n)?"
)


@lru_cache(maxsize=1)
def check_layout(context):
    """Verify the driver's atomic ABI once before allocating one int per work-item."""
    import pyopencl as cl

    cl.Program(
        context,
        """
        _Static_assert(sizeof(atomic_int) == sizeof(int), "signed atomic slots must be 32-bit words");
        _Static_assert(_Alignof(atomic_int) == _Alignof(int), "signed atomic and plain words must align alike");
        """,
    ).build(options=["-cl-std=CL3.0"])


def same_storage(feature, native, crossgl):
    """The C11 signed atomic and the signed word used as its storage on PoCL."""
    if feature.group != "c11-atomic" or feature.name not in _C11:
        return False
    inputs = ("int", "int") if _C11[feature.name] == "cmpxchg" else ("int",)
    return native == (
        *inputs,
        f"-> atomic {Type('int', opaque='atomic_int')!r}",
    ) and crossgl == (*inputs, f"-> atomic {Type('int')!r}")


def accepts(feature, native, translated):
    """Check both kernel signatures and every subscript before dispatch."""
    operation = OPERATIONS[feature.group].get(feature.name)
    if not operation or not native or not translated:
        return False
    inputs = "" if operation in ("inc", "dec") else "__global int* iin, "
    signed = inputs + "__global int* outp"
    output = (
        inputs + "__global atomic_int* outp"
        if feature.group == "c11-atomic"
        else signed
    )
    if native[2] != output or translated[2] not in (output, signed):
        return False
    before = _BODY.fullmatch(native[3])
    after = _BODY.fullmatch(translated[3])
    return (
        before is not None
        and before[1] == feature.name
        and after is not None
        and (after[1] is None or after[1] in _LEGACY or after[1] in _C11)
    )


def prepare(operation, initial):
    """Seed the output and compute its expected contents independently of both kernels."""
    import numpy as np

    old = initial.view(np.int32)
    # Both orders and signs for min/max, equal and unequal operands for compare-exchange.
    old[:] = np.resize([3, 7, -1, 9, 5, -6, 11, 0], len(old))
    if operation in ("inc", "dec"):
        return [], (old + (1 if operation == "inc" else -1)).view(np.uint32)
    data = np.resize(np.array([3, 5, -2, 9, -7, 0, 11, 42], np.int32), len(old) + 1)
    operand = data[:-1]
    if operation == "cmpxchg":
        expected = np.where(old == operand, data[1:], old)
    elif operation == "xchg":
        expected = operand
    else:
        apply = {
            "add": np.add,
            "sub": np.subtract,
            "and": np.bitwise_and,
            "or": np.bitwise_or,
            "xor": np.bitwise_xor,
            "min": np.minimum,
            "max": np.maximum,
        }[operation]
        expected = apply(old, operand)
    return [data], expected.view(np.uint32)
