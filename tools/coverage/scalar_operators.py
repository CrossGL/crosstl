"""Independent exact results for the scalar operator probes."""

import hashlib
import re

FOUR_BLOCKS = frozenset(
    {
        "bitwise-logic",
        "unsigned-float-conversion",
        "unsigned-negation",
        "unsigned-wraparound",
    }
)
_TYPES = frozenset(
    {
        "array-copy",
        "diagonal-matrix",
        "integer-literal-limits",
        "matrix-array",
        "matrix-from-vectors",
        "matrix-indexing",
        "non-square-matrix",
    }
)
NAMES = (
    FOUR_BLOCKS
    | _TYPES
    | frozenset(
        {
            "integer-vector-comparison",
            "signed-comparison",
            "unsigned-comparison",
            "float-comparison",
            "integer-to-float",
            "signed-to-unsigned",
            "chained-assignment",
            "vector-compound-assignment",
            "vector-shift",
            "vector-bitwise",
            "unsigned-vector-arithmetic",
            "unsigned-division",
            "unsigned-shift",
        }
    )
)
FLOAT_SUMMARIES = frozenset(
    {
        "vector-comparison",
        "vector-conversion",
        "vector-truncation",
        "vector-conditional",
        "vector-scalar-arithmetic",
        "vector-array",
        "vector-unary-operators",
    }
)
MIXED_VECTORS = FLOAT_SUMMARIES | {"bool-vector-logic", "bool-vector-conversion"}
INPUTS = {name: ("iin",) for name in NAMES}
NAMED_VECTOR_SOURCES = ("hlsl", "slang", "rust", "wgsl")
MATRIX_PRODUCTS = {
    "matrix-compound-assignment": "OpMatrixTimesMatrix OpVectorTimesMatrix",
    "matrix-product": "OpMatrixTimesMatrix",
    "vector-matrix-product": "OpVectorTimesMatrix",
}
NAMED_VECTOR_GROUPS = {
    **MATRIX_PRODUCTS,
    "matrix-negation": "OpFNegate OpTypeMatrix",
    "vector-scalar-product": "OpVectorTimesScalar",
    "vector-scalar-arithmetic": "OpFSub OpFDiv",
    "vector-array": "OpTypeArray OpTypeVector",
    "vector-unary-operators": "OpFNegate OpNot",
    "matrix-resize": "OpTypeMatrix OpCompositeConstruct",
    "swizzle": "OpVectorShuffle",
    "vector-conditional": "OpSelect OpTypeVector",
}
INPUTS.update(dict.fromkeys(MIXED_VECTORS - NAMED_VECTOR_GROUPS.keys(), ("fin", "iin")))
TIE_LANE = 3
TIE_INPUT = 8 - (1 << 31)


def category(name):
    if name == "vector-conditional":
        return "control-flow"
    return (
        "type"
        if name in _TYPES
        or name in (
            "bool-vector-conversion",
            "vector-conversion",
            "vector-array",
            "vector-truncation",
            "swizzle",
            "matrix-resize",
        )
        else "operator"
    )


def named_source(name, language):
    # glam only implements multiplication by a column vector.
    return language in NAMED_VECTOR_SOURCES and not (
        name == "vector-matrix-product" and language == "rust"
    )


def input_names(feature):
    if feature.name in NAMED_VECTOR_GROUPS:
        if (
            not named_source(feature.name, feature.language)
            or feature.group != NAMED_VECTOR_GROUPS[feature.name]
            or feature.spelling
        ):
            return None
        if feature.name in MATRIX_PRODUCTS or feature.name == "matrix-negation":
            return ("iin",)
        return ("fin", "iin") if feature.name in MIXED_VECTORS else ("fin",)
    return INPUTS.get(feature.name)


def accepts(feature, *, runtime=None):
    # These independent sums use the observed lavapipe addition order.
    # WARP keeps its original comparison until its grouping is verified.
    if runtime == "d3d12-warp" and feature.name in (
        "vector-unary-operators",
        "vector-array",
    ):
        return False
    return (
        feature.category == category(feature.name)
        and input_names(feature) is not None
        and feature.stage == "compute"
        and not feature.signature
        and not feature.counterpart
        and not feature.target
        and not feature.extension
    )


def seed(name, values, threads):
    if TIE_LANE >= min(threads, len(values)):
        return
    if name == "unsigned-comparison":
        # The seeded buffer duplicates lane 3 at 4. On the ordered input
        # ramp this changes -5 to INT_MIN, preserving every comparison bit.
        values[TIE_LANE] = TIE_INPUT
    elif name == "unsigned-division":
        # Preserve every original low dividend. Never count the tail beyond
        # the last invocation as a second measurement of the same input.
        k = int(values[TIE_LANE])
        if 0 <= k < 16 and (values[:threads] == k).sum() > 1:
            values[TIE_LANE] = k - 256
    elif name in (
        "bool-vector-conversion",
        "integer-vector-comparison",
        "unsigned-shift",
        "integer-to-float",
        "bitwise-logic",
        "signed-to-unsigned",
    ):
        active = values[:threads]
        if name == "bool-vector-conversion":
            # Nonzero includes both ordinary negatives and INT_MIN. The
            # repeated positive operands have the same masks as before.
            witnesses = (-4, -(1 << 31))
        elif name == "integer-vector-comparison":
            # Include the ties in u.x != 3 and u.x > 5. The ordered ramp
            # already has both; replace only duplicate compute inputs.
            witnesses = tuple(k for k in (3, 5) if k not in active)
        elif name == "bitwise-logic":
            # Separately exercise sign extension and truncation. Every
            # intermediate and the original sum remain exact in binary32.
            witnesses = (1 << 23, -(1 << 23), (1 << 23) - 1, 6 - (1 << 23))
        elif name == "integer-to-float":
            # Negative samples set bit 31 in the unsigned cast. The shader
            # drops the usual bias of 8 here, keeping both operands and
            # their sums exact multiples of the binary32 spacing below 2**32.
            witnesses = (-512, -(1 << 30))
        elif name == "signed-to-unsigned":
            # The shader subtracts 8 before casting. Cross both signed
            # boundaries at 8, 16 and 24 bits, still exact in binary32.
            witnesses = tuple(
                8 + value
                for width in (7, 15, 23)
                for value in (1 << width, -(1 << width) - 1)
            )
            # The seeded random upload does not include every low value.
            witnesses += tuple(k for k in range(16) if k not in active)
        else:
            # Bits 29 and 30 disappear on the left shift but reach the low
            # result bits on the right. The last input carries up to 2**24,
            # still exactly representable as a float.
            witnesses = (1 << 29, 1 << 30, (3 << 29) + 15, (1 << 21) - 1)
        for lane, sample in enumerate(witnesses, TIE_LANE):
            if lane >= len(active):
                break
            k = int(active[lane])
            if 0 <= k < 16 and (active == k).sum() > 1:
                active[lane] = sample


def _rule(name):
    if name == "vector-array":
        return "vector array components"
    if name == "vector-unary-operators":
        return "vector unary components"
    if name == "vector-scalar-arithmetic":
        return "vector-scalar arithmetic"
    if name == "vector-scalar-product":
        return "vector-scalar products"
    if name == "matrix-negation":
        return "negated matrix components"
    if name == "matrix-compound-assignment":
        return "compound matrix assignments"
    if name == "matrix-product":
        return "matrix products"
    if name == "vector-matrix-product":
        return "vector-matrix products"
    if name == "matrix-resize":
        return "resized matrix components"
    if name == "vector-conditional":
        return "selected vector components"
    if name == "swizzle":
        return "swizzled vector components"
    if name == "vector-truncation":
        return "truncated vector components"
    if name == "vector-conversion":
        return "numeric vector conversions"
    if name == "vector-comparison":
        return "floating vector comparisons"
    if name == "bool-vector-conversion":
        return "boolean vector conversions"
    if name == "bool-vector-logic":
        return "boolean vector logic"
    if name == "diagonal-matrix":
        return "diagonal matrix sums"
    if name == "vector-compound-assignment":
        return "vector compound assignments"
    if name == "matrix-from-vectors":
        return "matrix columns"
    if name == "matrix-array":
        return "matrix array elements"
    if name == "matrix-indexing":
        return "indexed matrix columns"
    if name == "array-copy":
        return "array copies"
    if name == "non-square-matrix":
        return "rectangular matrix products"
    if name == "integer-vector-comparison":
        return "integer vector comparisons"
    if name == "vector-shift":
        return "shifted vector components"
    if name == "vector-bitwise":
        return "bitwise vector components"
    if name == "unsigned-vector-arithmetic":
        return "unsigned vector arithmetic"
    if name == "integer-literal-limits":
        return "integer literal boundaries"
    if name == "chained-assignment":
        return "chained assignments"
    if name == "bitwise-logic":
        return "bitwise intermediates"
    if name == "integer-to-float":
        return "signed and unsigned integer conversions"
    if name == "signed-to-unsigned":
        return "signed and unsigned integer casts"
    if name == "unsigned-shift":
        return "unsigned shifts"
    if name == "unsigned-float-conversion":
        return "float and unsigned conversions"
    if name == "unsigned-negation":
        return "unsigned negations"
    if name == "unsigned-wraparound":
        return "wrapped sum, product and difference"
    return (
        "unsigned quotient and remainder"
        if name == "unsigned-division"
        else "comparison mask"
    )


def value(name, sample):
    """Compute a scalar result independently of the shader's operations."""
    if name == "vector-scalar-product":
        return 2 * float(sample) + 2
    if name == "matrix-negation":
        # n = -m and p = -3m. The weighted entries are -s, -1, -3, -9 and -3s.
        return -196_609 * int(sample) - 37_648
    if name == "matrix-compound-assignment":
        # Final columns (2s + 7, 12) and (4, 5), then (2s + 19, 9).
        return 131_074 * int(sample) + 10_704_071
    if name == "matrix-product":
        # (7s + s²/2, 1 + 19s/2) with weights 1 and 2.
        s = int(sample)
        return s * s / 2 + 26 * s + 2
    if name == "vector-matrix-product":
        return 8 * int(sample) + 4
    if name == "diagonal-matrix":
        # The diagonal of d is s and the diagonal of e is s + 2.
        return 69_633 * int(sample) + 131_072
    if name == "vector-compound-assignment":
        # The final vector is (s/2, 9/8, 2, 3).
        return int(sample) / 2 + 204_872
    if name == "matrix-from-vectors":
        # The columns are (s, 1) and (2, 3).
        return int(sample) + 120
    if name == "matrix-array":
        # Either the first top-left entry doubles or the final
        # bottom-right one (weighted by 2**17) does.
        s = int(sample)
        return 262_145 * s + 86_560 if s % 2 else 2 * s + 568_128
    if name == "matrix-indexing":
        # Fixed terms contribute 210. Select (s, 1) or (2, 3).
        return 213.5 if int(sample) % 2 else 210.5 + int(sample)
    if name == "array-copy":
        # a[0] stays s. The copy has 9 at the front and s + 3 at the end.
        return 11 * int(sample) + 12
    if name == "non-square-matrix":
        # The products are (s + 6, 9, 12) and (s + 5, 17).
        return 257 * int(sample) + 398_790
    if name == "integer-vector-comparison":
        # lt.y and all(eq) are true. Both any() results come from x.
        # The remaining second components and all(ne) are false.
        s = int(sample)
        return 34 + (1 if s < 4 else 4) + 8 * (s > 5) + 16 * (s <= 9) + 64 * (s != 3)
    if name == "vector-shift":
        # The top three bits of v.y contribute 1. The low byte of w.x
        # is 8 * s, and the second left shift wraps to zero.
        s = int(sample)
        scale = 2 ** (s % 4)
        return (
            s * scale
            + 20
            + (s // 2) * 256
            + ((64 + s) // scale) * 2048
            + (s + 1) * 262144
            + 4194304
        )
    if name == "vector-bitwise":
        # For inputs 0..15, c.x sets bit 0 and flips bit 3. The other
        # vectors are (15 - s, 5) and (259 - s % 4, 61443).
        s = int(sample)
        return (
            9
            + (s & 6)
            - (s & 8)
            + (3 + ((3 * s) & 8)) * 16
            + (95 - s) * 256
            + (3 - s % 4) * 32768
            + 15 * 131072
            + 3 * 2097152
        )
    if name == "unsigned-vector-arithmetic":
        # b.y wraps to UINT_MAX. Its quotient by 7 is 613566756,
        # with upper byte 36, and its remainder modulo 3 is zero.
        n = int(sample)
        b = 3 * n + 1
        low = b // 2 | (n & 8)
        return low + 15 * 64 + (b // 5 + b % 4) * 1024 + 36 * 65536
    if name == "integer-literal-limits":
        # The four high fields are 127, -8, 15 and 1. The cast of
        # 0xfffffff0 to signed contributes -16 before adding the input.
        return 131_072 * int(sample) - 1_972_097
    if name == "chained-assignment":
        # Expand the weights of 2s, 2s + 1, 4s + 2 and s + 1.
        # Correct integer and vector stores add another 2**21.
        return 69_698 * int(sample) + 2_164_768
    if name == "integer-to-float":
        n = int(sample)
        return 1.5 * n + (2**32 if n < 0 else -4)
    if name == "unsigned-shift":
        n = int(sample)
        return 8 + (n // 2**28) % 8 + 8 * (n % 2**29)
    if name == "unsigned-division":
        # Recover the original small argument independently of the shader's
        # offset calculation. 2**32 - 256 is a multiple of both 3 and 5.
        dividend = int(sample) % 256 + 7
        # Only the unsigned upper-range sample sets the witness bit.
        return dividend // 3 + dividend % 5 + (16 if sample < 0 else 0)
    s = int(sample) - 8
    if name == "signed-to-unsigned":
        # The cast back must restore the original signed operand. The
        # unsigned cast contributes its high nibble independently.
        return int(sample) + (s // 2**28) % 16
    if name == "signed-comparison":
        flags = s < 3, s >= -2, s == 4, s != 0
    elif name == "unsigned-comparison":
        u = s % (1 << 32)
        flags = u < 4, u >= 1 << 31, u > 5, u <= 2
    elif name == "float-comparison":
        # The shader compares exactly representable half-integers. For both
        # the strict test at 0.5 and the old test at 0.25, s must be <= 0.
        flags = s <= 0, s >= 2, s == 3, s != -4
    else:
        raise ValueError(name)
    return sum(int(bit) << index for index, bit in enumerate(flags))


def block_stores(body, name, output="outp", *, unsuffixed=False):
    """Recognize only the extra direct stores before checking the remaining indices."""
    if name not in FOUR_BLOCKS:
        return body
    from .execution import THREADS

    if THREADS != 64:
        # The three literal offsets are only valid for the 64-lane grid.
        return body
    offset = r"(?:64|128|192)"
    # Rust uses unsuffixed usize offsets. Its OpenCL C translation and the
    # one from SPIR-V cast each literal to uint. Other probes require a suffix.
    if unsuffixed:
        index = rf"i \+ (?:{offset}|\(\(uint\)\({offset}\)\))"
    else:
        index = rf"i \+ {offset}u"
    return re.sub(
        rf"(?m)^    {output}\[(?:{index}|\({index}\))\] = ",
        f"    {output}[i] = ",
        body,
    )


def wrap_values(sample):
    """Four exactly representable integers, independent of the shader's shifts."""
    # 0xffffffff + n + 1 is n modulo 2**32. Compute the remaining
    # operations in Python integers and split at the 24-bit float limit.
    n = int(sample) % 2**32
    product, low_product = divmod(n * 2654435761 % 2**32, 2**24)
    difference, low_difference = divmod((n - 16) % 2**32, 2**24)
    upper, lower = divmod(n, 2**16)
    summary = lower % 16 + (product // 16) * 16 + (difference // 16) * 256
    high = upper + (product % 16) * 2**16 + (difference % 16) * 2**20
    return summary + (lower // 16) * 4096, low_product, low_difference, high


def bitwise_values(sample):
    """Recover each operation from the integer's binary digits."""
    n = int(sample)
    bit0, bit2 = n % 2, n // 4 % 2
    masked = n // 2 % 4 * 2
    flipped = n + 5 - 2 * bit0 - 8 * bit2
    # OR restores bit two if the XOR cleared it.
    combined = flipped + 4 * bit2
    return combined - n - 1, masked, flipped, combined


def unsigned_float_values(sample):
    """Recover both high digits, the truncated fraction and the full converted value."""
    k = int(sample) % 16
    # The two uints are exact multiples of 2**28. Adding 2**31
    # modulo 2**32 rotates the sixteen values by eight positions.
    rotated = (k + 8) % 16
    summary = k * 16 + rotated * 512 + (11 * k // 4) * 8192
    return summary + (524288 if k < 8 else 0), 0, 0, rotated * 2**28


def negation_values(sample):
    """Compute the two negations in Python integers before splitting into bytes."""
    b = -int(sample) % 2**32
    c = (4 - int(sample)) % 2**32
    # The third expression, complement plus one, must always equal b.
    summary = b // 2**28 + (c // 2**28) * 16 + 256 + c % 16 * 512
    upper_b, low_b = divmod(b, 2**24)
    upper_c, low_c = divmod(c, 2**24)
    return summary, low_b, low_c, upper_b + upper_c * 256


def _mixed_vector(name, value, index):
    if name == "vector-array":
        import numpy as np

        # Reconstruct the dynamic y contribution directly. Preserve the
        # rounding of the last x component and each binary32 addition.
        slot = index % 3
        middle = index + (100 if slot == 1 else 0)
        first = np.float32(value + middle * 10)
        last = np.float32(value + 2) * np.float32(1024)
        return first + last + np.float32(index * slot + 100)
    if name == "vector-unary-operators":
        import numpy as np

        # Lavapipe groups the three constant y terms first. Subtracting
        # the two signed x contributions is then exact for 0 <= index < 16.
        y = np.float32(2 * 16 + 3 * 4096 + 2 * 1048576)
        x = np.float32(index * 256 + (index + 1) * 65536)
        return (y - np.float32(value)) - x
    if name == "vector-scalar-arithmetic":
        import numpy as np

        # The y components and the integer contribution are exact. Adding
        # their weights to x in one step can round a midpoint the wrong way.
        s = (1, 2, 4, 8)[index % 4]
        x = np.float32(1 - value) + np.float32(2 * (value + 3))
        y = np.float32(4 * (1 - s + 128 // s + 256 * (s + 3)))
        integers = np.float32(16384 * (57 + 31 * index))
        return x + y + integers + np.float32(4)
    if name == "vector-conditional":
        # Scaling a bounded binary32 input by a power of two is exact.
        return value * 16 + 1 if index > 7 else 32 + value * 4
    if name == "vector-truncation":
        # The 2- and 3-lane prefixes keep y=2, z=3, j.y=5 and c.y=7.
        return value + 8 + 48 + (index + 80) * 64 + (index * 2 + 7 * 32) * 8192
    if name == "vector-conversion":
        # -5 modulo 2**32 starts with 15 in the high nibble. The float
        # conversion truncates toward zero, including -2.75 in y.
        return (
            index
            - 5 * 16
            + int(value * 4) * 256
            - 2 * 4096
            + 15 * 65536
            + (int(index != 0) + 2) * 1048576
        )
    if name == "vector-comparison":
        # The original less-than bits distinguish all four outcomes.
        # The finite first component always equals itself.
        less = (2, 7) if index < 8 else (0, 3)
        return less[value < 0] + 8 * (index == 4)
    if name == "bool-vector-conversion":
        # The two numeric vectors end in zero. The final comparison
        # ends in true, and each conversion to a number must yield 0 or 1.
        return int(value != 0) + 4 * (index != 0) + 16 * (value > 1) + 32

    # c.y is true, so !b.y and d.y have identical bits. Exactly one
    # of all(e) and any(d) is true. The two extra checks must be false.
    negative = value < 0
    low = index <= 2
    odd = index % 2 != 0
    equal = negative == (not odd)
    return (
        int(not negative)
        + 34 * low
        + 4 * equal
        + (8 if equal and not low else 16)
        + 64 * odd
    )


def expected(name, inputs, threads, *, ordered_adds=False):
    import numpy as np

    if name == "matrix-resize":
        # One variable entry and the nonzero weighted terms of the four
        # matrices. Strict DXIL preserves each binary32 addition. Lavapipe
        # combines the constants before adding the input.
        constants = (2, 12, 32, 128, 512, 32768, 40960, 65536)
        values = inputs[:threads]
        for term in constants if ordered_adds else (sum(constants),):
            values = values + np.float32(term)
        return values.view(np.uint32)
    if name == "swizzle":
        values = inputs[:threads]
        # The original reads w+y. The next two stores read x through
        # different permutations. The final one checks their other lanes.
        return np.concatenate(
            (np.full_like(values, 4), values, values * 2, -values)
        ).view(np.uint32)
    if name in MIXED_VECTORS:
        values = (_mixed_vector(name, float(f), int(k)) for f, k in zip(*inputs))
        return np.fromiter(values, np.float32, count=threads).view(np.uint32)
    if name in FOUR_BLOCKS:
        operation = {
            "bitwise-logic": bitwise_values,
            "unsigned-float-conversion": unsigned_float_values,
            "unsigned-negation": negation_values,
            "unsigned-wraparound": wrap_values,
        }[name]
        values = [operation(k) for k in inputs[:threads]]
        return np.array(values, np.float32).T.flatten().view(np.uint32)
    values = np.fromiter(
        (value(name, k) for k in inputs[:threads]), np.float32, count=threads
    )
    return values.view(np.uint32)


def identify(rule, native, *buffers):
    """Identify the source and lowered module, input words and complete host oracle."""
    if not native:
        return rule
    source, assembly = native
    digest = hashlib.sha256()
    for data in (source.encode(), assembly.encode(), *(b.tobytes() for b in buffers)):
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return f"{rule}, reference {digest.hexdigest()}"


def reference(
    name, inputs, threads, words, unwritten, *, native=None, ordered_adds=False
):
    import numpy as np

    result = np.full(threads * words, unwritten, np.uint32)
    active = expected(name, inputs, threads, ordered_adds=ordered_adds)
    result[: active.size] = active
    buffers = inputs if name in MIXED_VECTORS else (inputs,)
    return result, name, active.size, identify(_rule(name), native, *buffers, result)


def mismatch(name, inputs, output, threads):
    """Only a complete native readback can establish a translated defect."""
    import numpy as np

    count = 4 * threads if name in FOUR_BLOCKS else threads
    if output.shape != (count,) or output.dtype != np.uint32:
        return "unexpected native scalar output storage"
    words = expected(name, inputs, threads)
    different = np.flatnonzero(output != words)
    if len(different):
        i = int(different[0])
        return (
            "its native probe diverged from the expected output\n"
            f"the native {name} wrote {int(output[i]):#010x} at word {i}, "
            f"expected {int(words[i]):#010x} ({_rule(name)})"
        )
    return ""
