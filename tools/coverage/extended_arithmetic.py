"""Read both result vectors of extended integer arithmetic."""

from __future__ import annotations

from .model import VOID, Param, Signature, Type

GLES = {
    "imulExtended": "signed",
    "umulExtended": "unsigned",
    "uaddCarry": "add",
    "usubBorrow": "subtract",
}
_SPIRV = {
    "OpSMulExtended": "imulExtended",
    "OpUMulExtended": "umulExtended",
    "OpIAddCarry": "uaddCarry",
    "OpISubBorrow": "usubBorrow",
}
NAMES = GLES.keys() | _SPIRV.keys()
# Adjacent invocations read overlapping triples. Include no-overflow cases,
# both directions of carry or borrow, and products with negative high words.
_WORDS = (
    0xFFFFFFFF,
    0x80000000,
    0x7FFFFFFF,
    2,
    0x80000000,
    0x80000001,
    0,
    1,
    0xAAAAAAAA,
    0x55555555,
    0x01234567,
    0x89ABCDEF,
    0xFFFF0000,
    0x0000FFFF,
)


def accepts(feature, *, building=False):
    """Only the exact three-lane GLSL signatures and their SPIR-V counterparts."""
    name, spelling = feature.name, ""
    # The SPIR-V input builder first emits GLSL, retaining the opcode
    # and its spelling. The semantic baseline uses the GLSL name directly.
    glsl_core = (
        building and feature.language == "glsl" and feature.group == "core-arithmetic"
    )
    if feature.language == "spirv" or glsl_core:
        if feature.group != "core-arithmetic":
            return False
        if name in _SPIRV:
            name = spelling = _SPIRV[name]
        elif not glsl_core or name not in GLES:
            return False
    elif (
        feature.language not in ("glsl", "gles")
        or feature.group != "integer-functions"
        or name not in GLES
    ):
        return False
    value = Type("int" if name == "imulExtended" else "uint", (3,))
    product = name in ("imulExtended", "umulExtended")
    signature = Signature(
        VOID if product else value,
        (Param(value),) * 2 + (Param(value, "out"),) * (2 if product else 1),
    )
    return (
        feature.category == "function"
        and feature.stage == "compute"
        and feature.crossgl == name
        and feature.spelling == spelling
        and not (feature.counterpart or feature.target or feature.extension)
        and feature.signature == signature
    )


def stores(dialect, arguments, signature, call, baseline):
    """The low vector precedes the high vector, as in each SPIR-V result pair."""
    kind = signature.params[0].type
    if baseline:
        # Keep the two address calculations out of the operation's semantic ID.
        invocation = []
        low, high = arguments[:2]
    elif signature.result == VOID:
        invocation = [dialect.statement(call)]
        high, low = arguments[2:]
    else:
        invocation = [dialect.declare(kind, "r", call)]
        low, high = "r", arguments[2]
    return kind, [
        *invocation,
        f"outp[2u * i] = {low};",
        f"outp[2u * i + 1u] = {high};",
    ]


def prepare(feature, names, data, threads, words, unwritten):
    if not accepts(feature) or len(data) != 1:
        return None
    buffer = "iin" if feature.crossgl == "imulExtended" else "uin"
    if names != (buffer,):
        return None
    return seed(feature.crossgl, data[0], threads, words, unwritten)


def seed(name, inputs, threads, words, unwritten):
    """Compute both vectors independently and require every padding word to survive."""
    import numpy as np

    operation = GLES[name]
    dtype = np.int32 if operation == "signed" else np.uint32
    if (
        inputs.dtype != dtype
        or inputs.ndim != 1
        or len(inputs) < threads + 5
        or words < 8
    ):
        return None
    active = inputs[: threads + 5]
    active.view(np.uint32)[:] = np.resize(np.array(_WORDS, np.uint32), len(active))
    expected = np.full(threads * words, unwritten, np.uint32)
    for i in range(threads):
        for lane in range(3):
            first, second = int(active[i + lane]), int(active[i + lane + 3])
            if operation == "add":
                result = first + second
                high = result >> 32
            elif operation == "subtract":
                result = first - second
                high = int(first < second)
            else:
                result = first * second
                high = result >> 32
            expected[8 * i + lane] = result & 0xFFFFFFFF
            expected[8 * i + 4 + lane] = high & 0xFFFFFFFF
    return expected
