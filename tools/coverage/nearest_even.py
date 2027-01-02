"""Boundary inputs for vector probes whose operation rounds halfway values to even."""

from __future__ import annotations

import re

from . import workgroup_barrier
from .model import DIRECTIONS, PAIR, Param, Signature, Type

# GLSL/ES round leaves ties to the implementation. Slang round and SPIR-V
# Round are not the operations being tested here either.
_OPERATIONS = {
    "gles": ("roundEven", 3),
    "glsl": ("roundEven", 3),
    "hlsl": ("round", 2),
    "slang": ("rint", 2),
    "spirv": ("RoundEven", 3),
    "wgsl": ("round", 3),
}
PRESERVES_ZERO = re.compile(
    r"^\s*OpExecutionMode\s+%\S+\s+SignedZeroInfNanPreserve\s+32\b", re.M
)


def accepts(result, runtime):
    """Only real Vulkan references with the exact one-input f32 probe layout."""
    feature = result.feature
    operation, width = _OPERATIONS.get(feature.language, ("", 0))
    if (
        runtime != "vulkan-lavapipe"
        or not width
        or result.reference
        or feature.name != operation
        or feature.category != "function"
        or feature.stage != "compute"
        or feature.counterpart
        or feature.target
        or feature.extension
    ):
        return False
    vector = Type("float", (width,))
    if feature.signature != Signature(vector, (Param(vector),)):
        return False
    if result.direction == PAIR:
        return result.into in _OPERATIONS and result.into != feature.language
    return (
        result.direction in DIRECTIONS
        and not result.into
        and feature.language in {"hlsl", "slang", "spirv", "wgsl"}
    )


def alternate(feature, names, data, threads, words, unwritten):
    """Fill every component with both signs of even and odd ties and their neighbors."""
    import numpy as np

    if names != ("fin",) or len(data) != 1:
        return None
    (source,) = data
    width = _OPERATIONS[feature.language][1]
    if (
        source.dtype != np.float32
        or source.ndim != 1
        or len(source) < threads + width - 1
    ):
        return None
    # 2**-22 is one binary32 ULP at 2.5. The neighbors distinguish an
    # unconditional adjustment of the even tie from a correct nearest round.
    values = (0.0, 0.5, 1.5, 2.5, 3.5, 2.5 - 2**-22, 2.5 + 2**-22, 0.5 + 2**-24)
    samples = np.array(
        [value * sign for value in values for sign in (1, -1)], np.float32
    )
    payload = np.resize(samples, source.shape)
    expected = np.full(threads * words, unwritten, np.uint32)
    stride = 4 if width == 3 else width
    count = stride * threads
    lanes = np.arange(threads)[:, None] + np.arange(width)[None, :]
    expected[:count].reshape(threads, stride)[:, :width] = np.rint(payload[lanes]).view(
        np.uint32
    )
    reference = (expected, feature.name, count, "halfway values round to even")
    return (payload,), reference


def combine(
    records, outputs, repeats, length, *, receipts=None, runtime="vulkan-lavapipe"
):
    """Require two complete readbacks per role, preserving a failed dispatch verbatim."""
    import numpy as np

    cases = {key: [] for pair in repeats.items() for key in pair}
    for record in records:
        key = record["case"]
        if key in cases:
            cases[key].append(record)
        else:
            yield record
    for first, second in repeats.items():
        device = None
        for key in (first, second):
            if len(cases[key]) != 1:
                break
            record = cases[key][0]
            if record.get("runtime") != runtime:
                break
            if record["outcome"] in {"preserved", "diverged"} and (
                key not in outputs
                or outputs[key].dtype != np.uint32
                or outputs[key].shape != (length,)
            ):
                break
            if (
                receipts
                and key in receipts
                and record["outcome"] in {"preserved", "diverged"}
            ):
                if any(
                    record.get(field) != expected
                    for field, expected in receipts[key].items()
                ):
                    break
                observed = (record.get("execution") or {}).get("device")
                if not observed or (device is not None and observed != device):
                    break
                device = observed
            if record["outcome"] != "preserved":
                yield {**record, "case": first}
                break
            if not workgroup_barrier.verified(record, key, runtime):
                break
        else:
            outputs[first] = np.concatenate((outputs[first], outputs.pop(second)))
            yield cases[first][0]
