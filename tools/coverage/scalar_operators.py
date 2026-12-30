"""Independent integer results for the scalar operator probes."""

import hashlib
import re

NAMES = frozenset(
    {
        "signed-comparison",
        "unsigned-comparison",
        "float-comparison",
        "unsigned-division",
        "unsigned-wraparound",
    }
)
TIE_LANE = 3
TIE_INPUT = 8 - (1 << 31)


def accepts(feature):
    return (
        feature.category == "operator"
        and feature.name in NAMES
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


def _rule(name):
    if name == "unsigned-wraparound":
        return "wrapped sum, product and difference"
    return (
        "unsigned quotient and remainder"
        if name == "unsigned-division"
        else "comparison mask"
    )


def value(name, sample):
    """The original quotient sum or the four predicate bits, starting with the low bit."""
    if name == "unsigned-division":
        # Recover the original small argument independently of the shader's
        # offset calculation. 2**32 - 256 is a multiple of both 3 and 5.
        dividend = int(sample) % 256 + 7
        # Only the unsigned upper-range sample sets the witness bit.
        return dividend // 3 + dividend % 5 + (16 if sample < 0 else 0)
    s = int(sample) - 8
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


def block_stores(body, name, output="outp"):
    """Recognize only the extra direct stores before checking the remaining indices."""
    if name != "unsigned-wraparound":
        return body
    index = r"i \+ (?:64|128|192)u"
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


def expected(name, inputs, threads):
    import numpy as np

    if name == "unsigned-wraparound":
        values = [wrap_values(k) for k in inputs[:threads]]
        return np.array(values, np.float32).T.flatten().view(np.uint32)
    values = np.fromiter(
        (value(name, k) for k in inputs[:threads]), np.float32, count=threads
    )
    return values.view(np.uint32)


def reference(name, inputs, threads, words, unwritten, *, native=None):
    import numpy as np

    result = np.full(threads * words, unwritten, np.uint32)
    active = expected(name, inputs, threads)
    result[: active.size] = active
    rule = _rule(name)
    if native:
        # Matrix targets can share a Vulkan reference. Distinguish changed
        # input programs, lowering, sample words and the entire host oracle.
        source, assembly = native
        digest = hashlib.sha256()
        for data in (
            source.encode(),
            assembly.encode(),
            inputs.tobytes(),
            result.tobytes(),
        ):
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
        rule += f", reference {digest.hexdigest()}"
    return result, name, active.size, rule


def mismatch(name, inputs, output, threads):
    """Only a complete native readback can establish a translated defect."""
    import numpy as np

    count = 4 * threads if name == "unsigned-wraparound" else threads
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
