"""Independent results for the scalar comparison operator probes."""

import hashlib

NAMES = frozenset({"signed-comparison", "unsigned-comparison", "float-comparison"})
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


def seed_unsigned(values):
    # The seeded buffer duplicates lane 3 at 4. On the ordered input ramp
    # this changes -5 to INT_MIN, preserving every comparison bit.
    values[TIE_LANE] = TIE_INPUT


def value(name, sample):
    """The four bits of the comparison result, starting with the low bit."""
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


def expected(name, inputs, threads):
    import numpy as np

    masks = np.fromiter(
        (value(name, k) for k in inputs[:threads]), np.float32, count=threads
    )
    return masks.view(np.uint32)


def reference(name, inputs, threads, words, unwritten, *, native=None):
    import numpy as np

    result = np.full(threads * words, unwritten, np.uint32)
    result[:threads] = expected(name, inputs, threads)
    rule = "comparison mask"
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
    return result, name, threads, rule


def mismatch(name, inputs, output, threads):
    """Only a complete native readback can establish a translated defect."""
    import numpy as np

    if output.shape != (threads,) or output.dtype != np.uint32:
        return "unexpected native comparison storage"
    words = expected(name, inputs, threads)
    different = np.flatnonzero(output != words)
    if len(different):
        i = int(different[0])
        return (
            "its native probe diverged from the expected output\n"
            f"the native {name} wrote {int(output[i]):#010x} at word {i}, "
            f"expected {int(words[i]):#010x} (comparison mask)"
        )
    return ""
