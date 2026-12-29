"""Exercise bit queries, fields and casts, then verify the native words."""

from __future__ import annotations

from . import bit_fields, extended_arithmetic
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
_CASTS = {"intBitsToFloat": "float", "uintBitsToFloat": "float"}
GLES = _GLSL | _CASTS | bit_fields.GLES | extended_arithmetic.GLES
_PROBES = {
    ("hlsl", "intrinsics"): (2, _HLSL),
    ("slang", "hlsl"): (2, _HLSL | {"asfloat": "float"}),
    ("slang", "core"): (1, {"bit_cast": "identity"}),
    ("glsl", "integer-functions"): (3, _GLSL),
    ("gles", "integer-functions"): (3, _GLSL),
    ("glsl", "common-functions"): (3, _CASTS),
    ("gles", "common-functions"): (3, _CASTS),
    ("wgsl", "builtin functions"): (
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
# A sign, exponent or fraction bit can change independently of all the
# others. Each one-bit change to this base still encodes a normal float.
_BASE = 0x41234567
_FLOAT_WORDS = (
    0,
    0x00800000,
    0x80800000,
    0x7F7FFFFF,
    0xFF7FFFFF,
    0x3F7FFFFF,
    0x3F800000,
    0x3F800001,
    _BASE,
    *(_BASE ^ (1 << bit) for bit in range(32)),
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


def _input(name):
    return "uint" if name == "uintBitsToFloat" else "int"


def _query(feature):
    profile = _PROBES.get((feature.language, feature.group))
    if not profile:
        return None
    width, operations = profile
    operation = operations.get(feature.name)
    if (
        not operation
        or feature.category != "function"
        or feature.stage != "compute"
        or feature.spelling != ("bit_cast<int>" if operation == "identity" else "")
    ):
        return None
    scalar = _input(feature.name)
    result = "float" if operation == "float" else "int"
    if feature.name in ("countbits", "firstbithigh", "firstbitlow"):
        result = "uint"
    shape = () if width == 1 else (width,)
    if feature.signature != Signature(
        Type(result, shape), (Param(Type(scalar, shape)),)
    ):
        return None
    return operation, width, scalar


def prepare(result, runtime, names, data, threads, words, unwritten):
    """Prepare inputs and exact readback for the original scalar and vector probes."""
    feature = result.feature
    if (
        result.reference
        or (feature.language == "gles" and not result.into)
        or runtime not in ("opengl-llvmpipe", "vulkan-lavapipe")
        or (
            runtime == "opengl-llvmpipe" and (feature.language != "glsl" or result.into)
        )
    ):
        return None
    if feature.name in bit_fields.NAMES:
        return bit_fields.prepare(feature, names, data, threads, words, unwritten)
    if feature.name in extended_arithmetic.NAMES:
        return extended_arithmetic.prepare(
            feature, names, data, threads, words, unwritten
        )
    query = _query(feature)
    buffer = "uin" if _input(feature.name) == "uint" else "iin"
    if query is None or names != (buffer,):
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
        and (
            _query(result.feature) is not None
            or bit_fields.accepts(result.feature)
            or extended_arithmetic.accepts(result.feature)
        )
    )


def es_words(name, inputs, threads, unwritten):
    """ES returns three-lane vectors with four-word strides and a separate tail guard."""
    if name in bit_fields.GLES:
        return bit_fields.es_words(name, inputs, threads, unwritten)
    if name in extended_arithmetic.GLES:
        return extended_arithmetic.seed(name, inputs, threads, 8, unwritten)
    return _seed(GLES[name], 3, _input(name), (inputs,), threads, 4, unwritten)


def _seed(operation, width, scalar, data, threads, words, unwritten):
    import numpy as np

    dtype = np.uint32 if scalar == "uint" else np.int32
    if len(data) != 1 or data[0].dtype != dtype or data[0].ndim != 1:
        return None
    source = data[0].view(np.uint32)[: threads + width - 1]
    cases = _FLOAT_WORDS if operation == "float" else _CASES
    if len(source) < max(threads + width - 1, len(cases)):
        return None
    if operation == "float":
        # Avoid interpreting the small random tail as subnormals on hosts
        # that may flush them to zero. Keep its low bits in the fraction.
        source[:] = (source & 0x007FFFFF) | 0xBF800000
    source[: len(cases)] = cases
    values = (
        source
        if operation in ("float", "identity")
        else np.array([_word(operation, int(x)) for x in source], np.uint32)
    )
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
