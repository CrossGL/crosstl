"""Exercise the full signed word in unary bit queries and verify the native result."""

from __future__ import annotations

from .model import Param, Signature, Type

_HLSL = {
    "countbits": "count",
    "firstbithigh": "msb",
    "firstbitlow": "lsb",
    "reversebits": "reverse",
}
_GLSL = {
    "bitCount": "count",
    "findMSB": "msb",
    "findLSB": "lsb",
    "bitfieldReverse": "reverse",
}
GLES = frozenset(_GLSL)
_PROBES = {
    "hlsl": ("intrinsics", 2, _HLSL),
    "slang": ("hlsl", 2, _HLSL),
    "glsl": ("integer-functions", 3, _GLSL),
    "gles": ("integer-functions", 3, _GLSL),
    "wgsl": (
        "builtin functions",
        3,
        {
            "countOneBits": "count",
            "countLeadingZeros": "clz",
            "countTrailingZeros": "ctz",
            "firstLeadingBit": "msb",
            "firstTrailingBit": "lsb",
            "reverseBits": "reverse",
        },
    ),
}
_MASK = 0xFFFFFFFF
_CASES = (
    0,
    _MASK,
    0x7FFFFFFF,
    0x80000001,
    0xFFFFFFFE,
    0xAAAAAAAA,
    0x55555555,
    0xFFFF0000,
    0x0000FFFF,
    0x01234567,
    0x89ABCDEF,
    *(1 << bit for bit in range(32)),
)


def _word(operation, x):
    if operation == "count":
        return x.bit_count()
    if operation == "reverse":
        return int(f"{x:032b}"[::-1], 2)
    if operation == "clz":
        return 32 - x.bit_length()
    if operation == "msb":
        # The signed overload looks for the first bit different from the sign.
        if x & 0x80000000:
            x ^= _MASK
        return (x.bit_length() - 1) & _MASK
    if x:
        return (x & -x).bit_length() - 1
    # Trailing-zero count and least significant set bit differ at zero.
    return 32 if operation == "ctz" else _MASK


def _query(feature):
    profile = _PROBES.get(feature.language)
    if not profile:
        return None
    group, width, operations = profile
    operation = operations.get(feature.name)
    if (
        not operation
        or feature.group != group
        or feature.category != "function"
        or feature.stage != "compute"
        or feature.spelling
    ):
        return None
    unsigned = feature.language in ("hlsl", "slang") and operation != "reverse"
    output = Type("uint" if unsigned else "int", (width,))
    if feature.signature != Signature(output, (Param(Type("int", (width,))),)):
        return None
    return operation, width


def prepare(result, runtime, names, data, threads, words, unwritten):
    """Prepare inputs and exact readback for the original signed vector probes."""
    feature = result.feature
    query = _query(feature)
    if (
        query is None
        or result.reference
        or (feature.language == "gles" and not result.into)
        or names != ("iin",)
        or runtime not in ("opengl-llvmpipe", "vulkan-lavapipe")
        or (
            runtime == "opengl-llvmpipe" and (feature.language != "glsl" or result.into)
        )
    ):
        return None
    return _seed(*query, data, threads, words, unwritten)


def es_row(result):
    """The ES worker runs only the native three-lane probes."""
    return (
        result.feature.language == "gles"
        and not result.feature.counterpart
        and not result.feature.target
        and not result.into
        and not result.reference
        and _query(result.feature) is not None
    )


def es_words(name, inputs, threads, unwritten):
    """ES returns an ivec3 array with a four-word stride and a separate tail guard."""
    return _seed(_GLSL[name], 3, (inputs,), threads, 4, unwritten)


def _seed(operation, width, data, threads, words, unwritten):
    import numpy as np

    if len(data) != 1 or data[0].dtype != np.int32 or data[0].ndim != 1:
        return None
    source = data[0].view(np.uint32)[: threads + width - 1]
    if len(source) < max(threads + width - 1, len(_CASES)):
        return None
    source[: len(_CASES)] = _CASES
    values = np.array([_word(operation, int(x)) for x in source], np.uint32)
    expected = np.full(threads * words, unwritten, np.uint32)
    # The third component ends at word two of a four-word stride.
    stride = 4 if width == 3 else width
    for lane in range(width):
        expected[lane : threads * stride : stride] = values[lane : threads + lane]
    return expected


def check_native(expected, output):
    """A failed source calculation leaves the translation unmeasured."""
    import numpy as np

    if expected.shape != output.shape or expected.dtype != output.dtype:
        return False, {"reason": "incomplete native bit query readback"}
    wrong = np.flatnonzero(output != expected)
    if len(wrong):
        i = int(wrong[0])
        return False, {
            "reason": (
                f"the native bit query wrote {int(output[i]):#010x} at word {i}, "
                f"expected {int(expected[i]):#010x}"
            )
        }
    return True, {}
