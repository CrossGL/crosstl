"""Word-exact function probes for OpenCL C and its ES translation."""

from __future__ import annotations

import re

from . import opencl_bitcasts, opencl_results
from .model import Param, Signature, Type

_CASTS = {
    "as_float": "intBitsToFloat",
    "as_int": "floatBitsToInt",
    "as_uint": "floatBitsToUint",
}
_ROUND = {"ceil", "floor", "rint", "trunc"}
_BINARY = {"step", "distance", "cross", "pow", "powr"}
POWERS = {"exp2", "log2", "pow"}
TERNARY = {"fma", "smoothstep"}
_ROOTS = {"sqrt", "rsqrt"}
FUNCTIONS = _CASTS.keys() | _ROUND | _BINARY | _ROOTS | POWERS | TERNARY | {"fract"}


def _arity(name):
    return 3 if name in TERNARY else 2 if name in _BINARY else 1


def layout(name):
    source = "iin" if name == "as_float" else "fin"
    result = {
        "as_int": "int",
        "as_uint": "uint",
        "cross": "vec4",
        "fract": "float2",
    }.get(name, "float")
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
    if f.name == "fract":
        return opencl_results.accepts(f)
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
    arity = _arity(f.name)
    group = {"step": "common", "smoothstep": "common", "distance": "geometric"}.get(
        f.name, "math"
    )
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
    elif f.name == "powr":
        # The ES peer is pow. Both operands are strictly positive in the probe.
        return partner.name == "pow" and es_vector(partner)
    elif partner.name != f.crossgl:
        return False
    return es_vector(partner)


def es_vector(partner):
    if not (_compute(partner) and partner.crossgl == partner.name):
        return False
    if partner.name in {"distance", "cross"}:
        group = "geometric-functions"
    elif partner.name in {"sqrt", "inversesqrt"} or partner.name in POWERS:
        group = "exponential-functions"
    else:
        group = "common-functions"
    source = {"intBitsToFloat": "int", "uintBitsToFloat": "uint"}.get(
        partner.name, "float"
    )
    result = {"floatBitsToInt": "int", "floatBitsToUint": "uint"}.get(
        partner.name, "float"
    )
    arity = _arity(partner.name)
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


def ternary_bounded(body):
    # Only fma and smoothstep read the next scalar after the pair.
    body = re.sub(
        r"^    float a2 = fin\[(?:i \+ 2u|\(i \+ 2u\))\];$",
        "",
        body,
        flags=re.MULTILINE,
    )
    return bounded(body)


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


# Each input also supplies another invocation's edges. They must increase
# strictly, so only the last scalar or last three vector components can
# exercise the lower clamp and the interior. Use distinct scalar uploads.
_STEP_OFFSETS = (-1, 1, 3)
SMOOTHSTEP_UPLOADS = len(_STEP_OFFSETS)


def smoothstep_samples(stride):
    import numpy as np

    from . import execution

    n = execution.THREADS
    i = np.arange(n + execution.SPAN)
    ramp = (4 * (i // stride - 10) + i % stride).astype(np.float32)
    tail = n + 2 * stride - 1
    lanes = np.arange(n)[:, None] + np.arange(stride)
    inputs, expected = [], []
    for j in range(0, SMOOTHSTEP_UPLOADS, stride):
        data = ramp.copy()
        data[tail : tail + stride] = (
            data[n - 1 : n - 1 + stride] + _STEP_OFFSETS[j : j + stride]
        )
        # At a quarter and three quarters, 3t² - 2t³ gives 5/32 and 27/32.
        result = np.ones_like(data)
        result[n - 1 : n - 1 + stride] = (0, 5 / 32, 27 / 32)[j : j + stride]
        inputs.append(data)
        expected.append(result[lanes])
    return inputs, np.concatenate(expected)


def power_samples(name, stride):
    import numpy as np

    from . import execution

    def binary32(exponents):
        # A positive normal power of two has only the biased exponent bits set.
        return ((exponents + 127).astype(np.uint32) << 23).view(np.float32)

    i = np.arange(execution.THREADS + execution.SPAN)
    if name in ("pow", "powr"):
        # Each exponent input also serves as another invocation's base.
        # Arrange the cycle so (2**a)**(2**b) has integral exponent a*2**b,
        # even at 16**0.25 and 4**0.5. All bases are positive.
        cycle = np.array([2, -1, 1, 2, 3, 4, -2, 1, 3, 1, 0, -2, 3, 2, 1, 0, 2, 0, 1])
        e = cycle[(i // stride + (i % stride) * 7) % len(cycle)]
        quarters = e[:-stride] << (e[stride:] + 2)
        return binary32(e), binary32(quarters // 4)
    exponent = i * 67 % 254 - 126
    exponent[:9] = [-126, -125, 126, 127, 1, -1, 0, 7, -7]
    x, y = exponent.astype(np.float32), binary32(exponent)
    return (x, y) if name == "exp2" else (y, x)


def fractional_parts():
    import numpy as np

    from . import execution

    # Exact multiples of 2**-26. For negative numbers near zero the
    # remainder can round to 1 in ES. OpenCL must clamp it below 1.
    i = np.arange(execution.THREADS + execution.SPAN, dtype=np.int64)
    units = (i * 37 % 127 - 63) * (1 << 23)
    units[:10] = [0, 0, 1, -1, 2, -2, 3, -3, 1 << 26, -(1 << 26)]
    whole, remainder = np.divmod(units, 1 << 26)
    values = np.ldexp(units.astype(np.float32), -26)
    whole = whole.astype(np.float32)
    values[1] = whole[1] = -0.0
    return values, np.ldexp(remainder.astype(np.float32), -26), whole


def samples(name):
    """Both devices get the same bytes. Check the native results against the host first."""
    import numpy as np

    from . import execution

    n = execution.THREADS
    count = n + execution.SPAN
    if name == "smoothstep":
        uploads, expected = smoothstep_samples(1)
        return uploads, expected.view(np.uint32).ravel()
    if name in POWERS or name == "powr":
        values, answers = power_samples(name, 1)
        return [values], answers[:n].view(np.uint32)
    if name == "fract":
        values, fraction, whole = fractional_parts()
        fraction = np.minimum(fraction, np.float32(1 - 2**-24))
        fraction[values == 0] = values[values == 0]
        pair = np.column_stack((fraction, whole))
        return [values], pair[:n].view(np.uint32).ravel()
    if name == "fma":
        # Each input is a multiple of 2^-13. Form the exact 2^-26 sum as an
        # integer before rounding once. The two cancellation results are
        # respectively -2^-26 and +2^-26, both zero with a rounded product.
        scale = 8192
        units = (np.arange(count, dtype=np.int64) * 37 % 127 - 63) * 1024
        units[:3] = [scale + 1, scale - 1, -scale]
        units[32:35] = [scale + 1, 1 - scale, scale]
        sums = units[:-2] * units[1:-1] + units[2:] * scale
        values = np.ldexp(units.astype(np.float32), -13)
        expected = np.ldexp(sums[:n].astype(np.float32), -26)
        return [values], expected.view(np.uint32)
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
