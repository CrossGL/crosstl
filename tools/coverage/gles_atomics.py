"""Unsigned GLSL ES atomic probes with one output word per invocation."""

from __future__ import annotations

import re

OPERATIONS = {
    "atomicAdd",
    "atomicAnd",
    "atomicOr",
    "atomicXor",
    "atomicExchange",
    "atomicMin",
    "atomicMax",
    "atomicCompSwap",
}

# Only the templates with one unsigned storage array in each block. Each
# invocation owns its output. The input importer qualifies the same members.
_BLOCKS = re.compile(
    r"layout\(std430, binding = ([01])\) buffer \w+ \{\s*uint (uin|outp)\[\];\s*\}(?: b([01]))?;"
)
_BODY = re.compile(
    r"\s*uint i = gl_GlobalInvocationID\.x;\s*"
    r"(?:uint a[12] = (?:b0\.)?uin\[(?:i \+ [01]u|\(i \+ [01]u\))\];\s*){0,2}"
    r"(?:(atomic\w+)\((?:b1\.)?outp\[i\], a[12](?:, a[12])?\);\s*)?\}\s*"
)


def checked_header(source: str, name: str, *, native: bool) -> str | None:
    """The remaining declarations to check, or None for an unsafe launch."""
    header, _, body = source.partition("void main() {")
    if len(re.findall(r"\bbuffer\b", header)) != 2 or re.search(r"#\s*define", header):
        return None
    if _BLOCKS.findall(header) not in (
        [("0", "uin", ""), ("1", "outp", "")],
        [("0", "uin", "0"), ("1", "outp", "1")],
    ):
        return None
    match = _BODY.fullmatch(body)
    if not match or (native and match[1] != name):
        return None
    # Even a dropped translation must run against the known initial value.
    return header if match[1] is None or match[1] in OPERATIONS else None


def expected(name: str, values, old):
    """Compute unsigned updates in the host's 32-bit words, including wraparound."""
    import numpy as np

    operand = values[: len(old)]
    if name == "atomicExchange":
        return operand
    if name == "atomicCompSwap":
        return np.where(old == operand, values[1 : len(old) + 1], old)
    return {
        "atomicAdd": np.add,
        "atomicAnd": np.bitwise_and,
        "atomicOr": np.bitwise_or,
        "atomicXor": np.bitwise_xor,
        "atomicMin": np.minimum,
        "atomicMax": np.maximum,
    }[name](old, operand)
