"""Disjoint returned and updated unsigned words in the ES-to-OpenCL atomic checks."""

from __future__ import annotations

import re

from . import gles_opencl_atomics as atomics

FUNCTIONS = frozenset(atomics.OPERATIONS.values())
accepts = atomics.unsigned


def matches(feature, partner):
    return atomics.matches(partner, feature)


def layout(name):
    return "uin", "uint"


def kernel_types(name):
    return "uint", "uint"


def bounded(body):
    from .execution import THREADS

    # checked_header already verifies the native update. Require its second store
    # to encode the returned word in a separate, equally sized region.
    return body.endswith(f"    outp[i + {THREADS}u] = ~original;\n}}\n")


_UPDATE = (
    r"atomic_(?:fetch_(?:and|or|xor)|exchange)_explicit\("
    r"\(volatile __global atomic_uint\*\)&b1\[i\], (?:a1|\d+u), "
    r"memory_order_relaxed, memory_scope_device\)"
)


def kernel_bounded(body, name):
    from .execution import THREADS

    # A dropped update or return must be observable. Neither the atomic slot
    # nor the second store may ever overlap another invocation or a guard.
    return bool(
        re.fullmatch(
            r"    uint a1 = b0\[\(i \+ 0u\)\];\n"
            rf"    uint original = (?:{_UPDATE}|b1\[i\]|\d+u);\n"
            rf"(?:    b1\[\(i \+ {THREADS}u\)\] = (?:\(~original\)|original|\d+u);\n)?"
            r"\s*\}\n?",
            body,
        )
    )


def samples(name):
    import numpy as np

    from . import execution, opencl_compute

    operand, old, updated = atomics.unsigned_samples(name)
    # A missing return cannot pass just because the guard has its bit pattern.
    expected = np.concatenate((updated, ~old))
    initial = np.full(
        len(expected) + opencl_compute._GUARD_WORDS, execution._UNWRITTEN, np.uint32
    )
    initial[: old.size] = old
    return [operand], initial, expected


def components(name, words):
    return words
