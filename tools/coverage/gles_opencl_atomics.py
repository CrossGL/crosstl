"""OpenCL and GLSL ES readbacks of one signed atomic per invocation."""

from __future__ import annotations

import re

from . import gles_atomics, opencl_atomics
from .model import Param, Signature, Type

# Only the legacy and explicitly relaxed operations that share a native ES
# counterpart and preserve the previous word. Keep C11 stores and default
# sequentially consistent operations out of this profile.
OPERATIONS = {
    name: "atomicExchange" if operation == "xchg" else "atomic" + operation.title()
    for group, members in opencl_atomics.OPERATIONS.items()
    for name, operation in members.items()
    if operation in ("and", "or", "xor", "xchg")
    and (
        group == "atomic"
        or (
            name.startswith(("atomic_fetch_", "atomic_exchange_"))
            and name.endswith("_explicit")
        )
    )
}


def matches(feature, partner):
    # The ES catalog records the unsigned overload. The generated program
    # must declare signed input and output buffers for the OpenCL kernel.
    return (
        feature.name in OPERATIONS
        and opencl_atomics.returns_word(feature)
        and partner.name == feature.crossgl
        and unsigned(partner)
    )


def unsigned(partner):
    word = Type("uint")
    return (
        partner.name in OPERATIONS.values()
        and partner.name == partner.crossgl
        and partner.stage == "compute"
        and partner.category == "function"
        and partner.group == "atomic-memory-functions"
        and not (
            partner.extension
            or partner.target
            or partner.spelling
            or partner.counterpart
        )
        and partner.signature == Signature(word, (Param(word, "inout"), Param(word)))
    )


def accepts(feature, source, kernel):
    if not opencl_atomics.returns_word(feature):
        return False
    native = kernel.fullmatch(source)
    return bool(
        opencl_atomics.reference_parameters(feature, native)
        and native[3].startswith("    int a1 = iin[i + 0u];\n")
        and native[3].count("iin[") == 1
    )


def remaining(source):
    """Recognize only operations on outp. Check every index separately in bounded."""
    return re.sub(r"\batomic(?:And|Or|Xor|Exchange)(?=\(outp\[)", "", source)


def bounded(body):
    from .execution import THREADS

    # No aliases or writes to the input or invocation index. The two
    # ranges of output addresses are disjoint, even if a store is missing.
    rest = re.sub(r"^    int a1 = iin\[\(i \+ 0u\)\];$", "", body, flags=re.MULTILINE)
    rest = re.sub(rf"\boutp\[(?:i|\(i \+ {THREADS}u\))\]", "", rest)
    return not re.search(r"\b(?:fin|iin|outp|i)\b|#", rest)


def unsigned_samples(operation):
    """Use different low-bit patterns so every update changes the preloaded word."""
    import numpy as np

    from .execution import THREADS

    lane = np.arange(THREADS, dtype=np.uint32)
    old = (lane << 8) | ((lane & 1) << 31) | 5
    operand = (lane << 8) | (lane << 16) | ((lane & 2) << 30) | 3
    # Exchange and bitwise operations are identical on signed and unsigned bits.
    return operand, old, gles_atomics.expected(operation, operand, old)


def samples(name):
    import numpy as np

    operand, old, updated = unsigned_samples(OPERATIONS[name])
    return operand.view(np.int32), old, np.concatenate((updated, old))
