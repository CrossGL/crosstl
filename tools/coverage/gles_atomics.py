"""GLSL ES atomic probes with private storage words or a shared cell per invocation."""

from __future__ import annotations

import re

from .atomic_results import UNSIGNED as OPERATIONS

SHARED = {
    "atomic-add": ["atomicAdd"],
    "atomic-exchange": ["atomicExchange"],
    "atomic-compare-exchange": ["atomicCompSwap"],
    "atomic-min-max": ["atomicMax", "atomicMin"],
}
_CELL = re.compile(r"\b(atomic\w+)\(cell,")
_ARRAY = re.compile(
    r"layout\(std430, binding = [01]\) buffer \w+ \{\s*(\w+ \w+)\[\];\s*\}(?: b[01])?;"
)


def single_lane(source, *, shared):
    """A counter or shared cell is safe only in these single-lane templates."""
    arrays = ["int iin", "float outp"] if shared else ["float fin", "uint outp"]
    return (
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;" in source
        and not re.search(r"#\s*define", source)
        and _ARRAY.findall(source) == arrays
    )


def shared_remaining(source, name, *, native):
    """Allow only operations on the known cell. Leave any barriers visible."""
    calls = _CELL.findall(source)
    if native and (calls != SHARED[name] or source.count("shared int cell;") != 1):
        return None
    if any(call not in OPERATIONS for call in calls):
        return None
    return _CELL.sub("", source.replace("shared int cell;", "", 1))


def shared_expected(name, values):
    """The probe encodes its returned words and the final cell as an exact float."""
    import numpy as np

    if name == "atomic-add":
        return values * 100 + (values + 5)
    if name == "atomic-exchange":
        return values * 100 + 20
    if name == "atomic-compare-exchange":
        old = values & 3
        return old * 100 + np.where(old == 3, 20, old)
    old = values - 8
    first = np.maximum(old, -3)
    return old * 100 + first * 10 + np.minimum(first, 2)


# Only the templates with one unsigned storage array in each block. Each
# invocation owns its output. The input importer qualifies the same members.
_BLOCKS = re.compile(
    r"layout\(std430, binding = ([01])\) buffer \w+ \{\s*uint (uin|outp)\[\];\s*\}(?: b([01]))?;"
)
_BODY = re.compile(
    r"\s*uint i = gl_GlobalInvocationID\.x;\s*"
    r"(?:uint a[12] = (?:b0\.)?uin\[(?:i \+ [01]u|\(i \+ [01]u\))\];\s*){0,2}"
    r"(?:(?P<save>uint original = )?(?P<call>atomic\w+)\((?:b1\.)?outp\[i\], a[12](?:, a[12])?\);\s*)?"
    r"(?:(?:b1\.)?outp\[(?P<slot>i \+ \d+u|\(i \+ \d+u\))\] = "
    r"(?:~?original|\(~?original\)|\d+u);\s*)?\}\s*"
)


def checked_header(source: str, name: str, *, native: bool) -> str | None:
    """The remaining declarations to check, or None for an unsafe launch."""
    from .execution import THREADS

    header, _, body = source.partition("void main() {")
    if len(re.findall(r"\bbuffer\b", header)) != 2 or re.search(r"#\s*define", header):
        return None
    if _BLOCKS.findall(header) not in (
        [("0", "uin", ""), ("1", "outp", "")],
        [("0", "uin", "0"), ("1", "outp", "1")],
    ):
        return None
    match = _BODY.fullmatch(body)
    if not match:
        return None
    save, call, slot = match.groups()
    if native and (call != name or not save or not slot):
        return None
    # A missing translation store is measurable. An unproved address might
    # overlap another lane or the guard and cannot be dispatched.
    if slot and slot not in (f"i + {THREADS}u", f"(i + {THREADS}u)"):
        return None
    # Even a dropped translation must run against the known initial value.
    return header if call is None or call in OPERATIONS else None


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
