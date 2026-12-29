"""One deterministic signed atomic update per OpenCL work-item.

Read the final value of the caller's slot and the word returned by each
signed update or load in separate ranges. A weak exchange may fail
spuriously, and flags have a different ABI.
Helper functions and operations on shared slots need a separate launch check.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .model import Param, Signature, Type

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
        "atomic_load": "load",
        "atomic_load_explicit": "load",
        "atomic_store": "xchg",
        "atomic_store_explicit": "xchg",
        "atomic_init": "xchg",
        "atomic_compare_exchange_strong": "cmpxchg",
    }
)
OPERATIONS = {"atomic": _LEGACY, "c11-atomic": _C11}


def _word_result(group, name):
    return name in OPERATIONS.get(group, {}) and (
        group == "atomic"
        or name.startswith(("atomic_fetch_", "atomic_exchange", "atomic_load"))
    )


def returns_word(feature):
    """Only the native signed overload with its exact CrossGL counterpart."""
    if (
        feature.language != "opencl"
        or feature.category != "function"
        or feature.stage != "compute"
        or feature.spelling
        or feature.extension
        or feature.target
        or not _word_result(feature.group, feature.name)
    ):
        return False
    operation = OPERATIONS[feature.group][feature.name]
    word = Type("int")
    args = () if operation in ("inc", "dec", "load") else (Param(word),)
    spelling = {
        "inc": "atomicAdd({0}, 1)",
        "dec": "atomicSub({0}, 1)",
        "xchg": "atomicExchange",
    }.get(operation, "atomic" + operation.title())
    signed = Signature(word, (Param(word, "inout"), *args))
    if feature.group == "atomic":
        return (
            not feature.counterpart
            and feature.crossgl == spelling
            and feature.signature == signed
        )
    if feature.name.endswith("_explicit"):
        args = (*args, Param(Type("uint", opaque="memory_order"), "const"))
    else:
        # Only the explicit calls take relaxed order. Defaults keep their
        # original OpenCL operation and its sequentially consistent order.
        spelling = "opencl_" + feature.name
    slot = Param(Type("int", opaque="atomic_int"), "inout")
    return (
        feature.counterpart == signed
        and feature.crossgl == spelling
        and feature.signature == Signature(word, (slot, *args))
    )


def result_store(feature):
    if not returns_word(feature):
        return ""
    if feature.group == "atomic":
        return "plain"
    return (
        "atomic_store_explicit"
        if feature.name.endswith("_explicit")
        else "atomic_store"
    )


def stores(kind, language, call, baseline, threads):
    """Preserve the update at i and keep the second index in the baseline."""
    value = "0" if baseline else call
    slot = f"outp[i + {threads}u]"
    if kind == "plain":
        store = f"{slot} = original;"
    elif kind == "atomic_store":
        store = (
            f"atomic_store(&{slot}, original);"
            if language == "opencl"
            else f"opencl_atomic_store({slot}, original);"
        )
    elif language == "opencl":
        store = f"atomic_store_explicit(&{slot}, original, memory_order_relaxed);"
    else:
        store = f"atomicStore({slot}, original);"
    return [f"int original = {value};", store]


# Accept only the scalar loads and direct slot update emitted by these probes.
# A dropped update in the translation remains observable against the preload.
_BODY = re.compile(
    r"(?:    int a[12] = iin\[(?:i \+ [01]u|\(i \+ [01]u\))\];\n){0,2}"
    r"(?:    (?P<result>int original = )?(?P<op>atom(?:ic)?_[a-z_]+)"
    r"\((?:\(volatile __global atomic_int\*\))?&outp\[i\]"
    r"(?:, (?:&?a[12]|\(-(?:a1|1)\)|[01]|memory_order_relaxed|memory_scope_device))*\);\n)?"
)


def has_result(kernel):
    """Read the approved kernel's output layout again in the device worker."""
    return kernel is not None and _BODY.match(kernel[3])["result"] is not None


def _operation(body, returned, *, native):
    from .execution import THREADS

    update = _BODY.match(body)
    tail = body[update.end() :]
    if returned and update["result"]:
        index = rf"(?:i \+ {THREADS}u|\(i \+ {THREADS}u\))"
        if returned == "plain":
            store = rf"    outp\[{index}\] = (?:original|[01]);\n"
        else:
            order = (
                r", memory_order_relaxed(?:, memory_scope_device)?"
                if returned == "atomic_store_explicit"
                else ""
            )
            store = (
                rf"    {returned}\((?:\(volatile __global atomic_int\*\))?"
                rf"&outp\[{index}\], (?:original|[01]){order}\);\n"
            )
        if tail and not re.fullmatch(store, tail):
            return None
        if native and not tail:
            return None
    elif tail or update["result"] or (native and returned):
        return None
    return update


@lru_cache(maxsize=1)
def check_layout(context):
    """Verify the driver's atomic ABI before allocating the signed slots."""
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
    count = {"cmpxchg": 2, "load": 0}.get(_C11[feature.name], 1)
    inputs = ("int",) * count
    return native == (
        *inputs,
        f"-> atomic {Type('int', opaque='atomic_int')!r}",
    ) and crossgl == (*inputs, f"-> atomic {Type('int')!r}")


def accepts(feature, native, translated):
    """Check both kernel signatures and every subscript before dispatch."""
    operation = OPERATIONS[feature.group].get(feature.name)
    if not operation or not native or not translated:
        return False
    inputs = "" if operation in ("inc", "dec", "load") else "__global int* iin, "
    signed = inputs + "__global int* outp"
    output = (
        inputs + "__global atomic_int* outp"
        if feature.group == "c11-atomic"
        else signed
    )
    if native[2] != output or translated[2] not in (output, signed):
        return False
    returned = result_store(feature)
    if not returned and _word_result(feature.group, feature.name):
        # A load with a discarded result cannot prove anything about a launch.
        if feature.signature or operation == "load":
            return False
    before = _operation(native[3], returned, native=True)
    after = _operation(translated[3], returned, native=False)
    return (
        before is not None
        and before["op"] == feature.name
        and after is not None
        and (after["op"] is None or after["op"] in _LEGACY or after["op"] in _C11)
    )


def prepare(operation, initial):
    """Seed the output and compute its expected contents independently of both kernels."""
    import numpy as np

    old = initial.view(np.int32)
    # Both orders and signs for min/max, equal and unequal operands for compare-exchange.
    old[:] = np.resize([3, 7, -1, 9, 5, -6, 11, 0], len(old))
    if operation == "load":
        return [], initial.copy()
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
