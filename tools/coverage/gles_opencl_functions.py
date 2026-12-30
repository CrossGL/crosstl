"""Word-exact function probes for OpenCL C and its ES translation."""

from __future__ import annotations

import re

from . import opencl_bitcasts
from .model import Param, Signature, Type

_CASTS = {
    "as_float": "intBitsToFloat",
    "as_int": "floatBitsToInt",
    "as_uint": "floatBitsToUint",
}
_ROUND = {"ceil", "floor", "rint", "trunc"}
_BINARY = {"step", "distance", "cross"}
_ROOTS = {"sqrt", "rsqrt"}
FUNCTIONS = _CASTS.keys() | _ROUND | _BINARY | _ROOTS


def layout(name):
    source = "iin" if name == "as_float" else "fin"
    result = {"as_int": "int", "as_uint": "uint", "cross": "vec4"}.get(name, "float")
    return (source,), result


def _compute(f):
    return (
        f.category == "function"
        and f.stage == "compute"
        and not (f.extension or f.target or f.spelling or f.counterpart)
    )


def accepts(f):
    if not (_compute(f) and f.name in FUNCTIONS):
        return False
    if f.name == "cross":
        v = Type("float", (4,))
        return (
            f.group == "geometric"
            and f.crossgl == f.name
            and f.signature == Signature(v, (Param(v), Param(v)))
        )
    if f.name in _CASTS:
        return (
            f.crossgl == _CASTS[f.name]
            and opencl_bitcasts.checked(f.name, f.group)
            and opencl_bitcasts.accepts(f, layout(f.name))
        )
    arity = 2 if f.name in _BINARY else 1
    group = {"step": "common", "distance": "geometric"}.get(f.name, "math")
    return (
        f.group == group
        and f.crossgl == {"rint": "roundEven", "rsqrt": "inversesqrt"}.get(
            f.name, f.name
        )
        and f.signature == Signature(Type("float"), (Param(Type("float")),) * arity)
    )


def matches(f, partner):
    if not accepts(f):
        return False
    # The matrix groups all bit transfers under OpBitcast. Its ES row
    # checks a vector overload, while the translated scalar is compiled and
    # bound with the original OpenCL argument and result types.
    if f.name in _CASTS:
        if partner.name not in _CASTS.values():
            return False
    elif partner.name != f.crossgl:
        return False
    return es_vector(partner)


def es_vector(partner):
    if not (_compute(partner) and partner.crossgl == partner.name):
        return False
    if partner.name in {"distance", "cross"}:
        group = "geometric-functions"
    elif partner.name in {"sqrt", "inversesqrt"}:
        group = "exponential-functions"
    else:
        group = "common-functions"
    source = {"intBitsToFloat": "int", "uintBitsToFloat": "uint"}.get(
        partner.name, "float"
    )
    result = {"floatBitsToInt": "int", "floatBitsToUint": "uint"}.get(
        partner.name, "float"
    )
    arity = 2 if partner.name in _BINARY else 1
    signature = Signature(
        Type(result, () if partner.name == "distance" else (3,)),
        (Param(Type(source, (3,))),) * arity,
    )
    return partner.group == group and partner.signature == signature


# Adjacent inputs alias another invocation's reads. Admit only the
# read-only declaration initializers with literal offsets in the templates.
_READ = re.compile(
    r"^    (?:int|float) a[01] = (?:fin|iin)\[(?:i \+ [01]u|\(i \+ [01]u\))\];$",
    re.MULTILINE,
)


def bounded(body):
    rest = re.sub(r"\boutp\[i\]\s*=(?!=)", "", _READ.sub("", body))
    return not re.search(r"\b(?:fin|iin|outp|i)\b|#", rest)


def cross_bounded(body, *, kernel=False):
    # These four-component constructors read overlapping input windows.
    # Permit only constant offsets and stores to this invocation's vector.
    kind = r"float4 a[01] = \(float4\)" if kernel else r"vec4 a[01] = vec4"
    index = r"i \+ [0-7]u" if kernel else r"\(i \+ [0-7]u\)"
    args = ", ".join([rf"fin\[{index}\]"] * 4)
    rest = re.sub(rf"^    {kind}\({args}\);$", "", body, flags=re.MULTILINE)
    rest = re.sub(r"\boutp\[i\]\s*=(?!=)", "", rest)
    return not re.search(
        r"\b(?:fin|outp|i|__kernel|barrier|atomic_\w*)\b|#|/\*|//|\\", rest
    )


def cross_samples(width):
    import numpy as np

    from . import execution

    # Small integer eighths keep both products and the subtraction exact.
    # Each of the 64 overlapping windows produces a distinct vector.
    i = np.arange(execution.THREADS + execution.SPAN)
    nums = i * (i + 1) % 163 - 81
    idx = i[: execution.THREADS, None] + np.arange(3)
    a, b = nums[idx], nums[idx + width]
    j, k = [1, 2, 0], [2, 0, 1]
    expected = (a[:, j] * b[:, k] - a[:, k] * b[:, j]).astype(np.float32) / 64
    if width == 4:
        # OpenCL's float4 cross product ignores both w inputs and writes +0.
        expected = np.pad(expected, ((0, 0), (0, 1)))
    return nums.astype(np.float32) / 8, expected


def root_samples(name):
    import numpy as np

    from . import execution

    # Build the inputs from their exact answers. Keep every nonzero value
    # normal. Positive powers of four also have an exact reciprocal root.
    i = np.arange(execution.THREADS + execution.SPAN)
    if name == "rsqrt":
        exponent = i * 67 % 127 - 63
        unit = np.ones(len(i), np.float32)
        return np.ldexp(unit, 2 * exponent), np.ldexp(unit, -exponent)
    roots = np.ldexp((1 + (i * 39 % 63) / 64).astype(np.float32), i * 67 % 121 - 60)
    roots[:6] = [0.0, -0.0, 1.0, 0.5, 2.0**-63, 2.0**63]
    squares = roots * roots
    squares[1] = -0.0
    return squares, roots


def samples(name):
    """Both devices get the same bytes. Check the native results against the host first."""
    import numpy as np

    from . import execution

    n = execution.THREADS
    count = n + execution.SPAN
    if name in _ROOTS:
        values, expected = root_samples(name)
        return [values], expected[:n].view(np.uint32)
    if name == "cross":
        values, expected = cross_samples(4)
        return [values], expected.view(np.uint32).ravel()
    if name in _CASTS:
        inputs, _ = opencl_bitcasts.prepare(name, count)
        words = inputs[0].view(np.uint32)
        # Keep signed zero and finite boundaries. Add subnormals, infinities,
        # signaling and quiet NaNs of both signs without a float conversion.
        bits = np.array(
            [
                1,
                0x007FFFFF,
                0x7F800000,
                0x7F800001,
                0x7FA12345,
                0x7FC00000,
                0x7FC0DEAD,
                0x7FFFFFFF,
            ],
            np.uint32,
        )
        words[16:32] = np.concatenate((bits, bits | np.uint32(0x80000000)))
        return inputs, words[:n].copy()
    # A nonrepeating run of eighths, with both signs of zero, exact ties
    # and equal neighbors for step and distance.
    values = ((np.arange(count, dtype=np.float32) * 37) % 127 - 63) / 8
    prefix = np.array([0, 0.5, 1.5, 2.5, 0.25, 0.75, 3.125, 1], np.float32)
    values[:16:2], values[1:16:2] = prefix, -prefix
    values[16:20] = [1, 1, -1, -1]
    if name == "distance":
        # The source computes scalar distance. Differences of these small
        # binary fractions and their squares are exactly representable.
        expected = np.abs(values[:-1] - values[1:])
    elif name == "step":
        expected = (values[1:] >= values[:-1]).astype(np.float32)
    else:
        anchors = np.array([0.5, 1.0, 2.0, 2**23, 2**24], np.float32)
        above = np.nextafter(anchors, np.float32(np.inf))
        below = np.nextafter(anchors, np.float32(-np.inf))
        values[32:62] = np.concatenate(
            (below, anchors, above, -below, -anchors, -above)
        )
        values[62:64] = [np.inf, -np.inf]
        rounding = {
            "rint": np.rint,
            "floor": np.floor,
            "ceil": np.ceil,
            "trunc": np.trunc,
        }
        expected = rounding[name](values)
    return [values], expected[:n].view(np.uint32)
