"""Observe the original word separately from each HLSL or Slang atomic update."""

from __future__ import annotations

from .model import VOID, Param, Signature, Type

_OVERLOADS = {
    ("hlsl", "InterlockedCompareExchange"): "uint",
    ("hlsl", "InterlockedCompareExchangeFloatBitwise"): "float",
    ("hlsl", "InterlockedExchange"): "float",
    ("slang", "InterlockedCompareExchange"): "int",
}


def accepts(feature):
    scalar = _OVERLOADS.get((feature.language, feature.name))
    if (
        not scalar
        or feature.group != ("intrinsics" if feature.language == "hlsl" else "hlsl")
        or feature.category != "function"
        or feature.stage != "compute"
        or feature.name != feature.crossgl
        or feature.spelling
        or feature.counterpart
        or feature.extension
        or feature.target
    ):
        return False
    word = Type(scalar)
    inputs = 1 if feature.name == "InterlockedExchange" else 2
    return feature.signature == Signature(
        VOID,
        (Param(word, "inout"),) + (Param(word),) * inputs + (Param(word, "out"),),
    )


def stores(dialect, arguments, signature, call, baseline):
    """Keep the old word distinct from an untouched slot without changing the atomic."""
    from .execution import THREADS

    word = signature.params[0].type
    # Every original value is the fill word. Negation toggles the sign of
    # that finite float. Complementing an integer also distinguishes a lost store.
    op = "-" if word.scalar == "float" else "~"
    original = arguments[1] if baseline else arguments[-1]
    return word, [
        dialect.keep(True) if baseline else dialect.statement(call),
        f"outp[i + {THREADS}u] = {op}{original};",
    ]


def prepare(feature, names, data, threads, words, unwritten):
    """Compute the final buffer and encoded original values directly on the input bits."""
    import numpy as np

    scalar = feature.signature.params[0].type.scalar
    buffer, dtype = {
        "uint": ("uin", np.uint32),
        "int": ("iin", np.int32),
        "float": ("fin", np.float32),
    }[scalar]
    if (
        names != (buffer,)
        or len(data) != 1
        or data[0].dtype != dtype
        or data[0].ndim != 1
        or len(data[0]) < threads + 1
    ):
        return None
    inputs = data[0].view(np.uint32)
    expected = np.full(threads * words, unwritten, dtype=np.uint32)
    if feature.name == "InterlockedExchange":
        expected[:threads] = inputs[:threads]
    else:
        expected[:threads] = np.where(
            inputs[:threads] == unwritten, inputs[1 : threads + 1], unwritten
        )
    mask = 0x80000000 if scalar == "float" else 0xFFFFFFFF
    expected[threads : 2 * threads] = unwritten ^ mask
    return expected


def check_native(expected, output, threads):
    import numpy as np

    if output.shape != expected.shape or output.dtype != expected.dtype:
        return False, {"reason": "incomplete native interlocked readback"}
    wrong = np.flatnonzero(expected != output)
    if not len(wrong):
        return True, {}
    i = int(wrong[0])
    role = ("updated word", "original word", "guard")[min(i // threads, 2)]
    return False, {
        "reason": (
            f"native interlocked {role} at {i} is {int(output[i]):#010x}, "
            f"expected {int(expected[i]):#010x}"
        )
    }
