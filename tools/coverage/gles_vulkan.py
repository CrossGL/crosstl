"""The GLSL ES resource probes that explicitly require Vulkan.

Bind the reflected SPIR-V only after checking the probe's ABI. Otherwise
moving a uniform to another set could pass because the Vulkan host follows
the shader to its new binding. No ES context can establish this result.
"""

from __future__ import annotations

import re
from pathlib import Path

from .model import DIRECTIONS, Result

THREADS = 64
# The descriptor-set probe reads scale alone, both push blocks also read bias.
OFFSETS = {
    "push-constant": (0, 4),
    "push-constant-offset": (16, 20),
    "descriptor-set": (0,),
}


def accepts(result: Result) -> bool:
    """Rows with a Vulkan target and a host oracle, never ordinary ES kernels or pairs."""
    feature = result.feature
    return (
        feature.language == "gles"
        and feature.target == "vulkan"
        and feature.stage == "compute"
        and feature.category == "resource"
        and feature.name in OFFSETS
        and feature.signature is None
        and not feature.extension
        and result.direction in DIRECTIONS
        and not result.into
        and not result.reference
    )


def layout_error(name: str, path: Path, text: str, defined: dict) -> str:
    """Check decorations on the compiled blocks, independent of source or debug names."""
    from tests.conformance.interface import InterfaceChanged, interface

    if not re.search(r"^\s*OpSource ESSL (?:310|320)$", text, re.M):
        return "expected a GLSL ES compute module"
    try:
        layout = interface(path, "spirv", 1, constants=True)
    except InterfaceChanged as error:
        return str(error)
    if layout["group"] != (1, 1, 1) or layout.get("resources"):
        return "expected a single invocation and no image or sampler resources"
    uniform = name == "descriptor-set"
    expected = (
        {"kind": "uniform", "set": 1, "slot": 3}
        if uniform
        else {"kind": "push", "slot": None}
    )
    if layout["constants"] != expected:
        return f"expected {expected}, found {layout['constants']}"

    # glslang writes StorageBuffer rather than Uniform/BufferBlock for Vulkan 1.1.
    # Require exactly two dense float arrays. Verify every member offset of
    # the constants block even if the compiler optimizes away a load.
    offsets = {
        (block, int(member)): int(value)
        for block, member, value in re.findall(
            r"^\s*OpMemberDecorate (%\S+) (\d+) Offset (\d+)$", text, re.M
        )
    }
    strides = set(re.findall(r"^\s*OpDecorate (%\S+) ArrayStride 4$", text, re.M))
    floating = {key for key, spec in defined.items() if spec == ("OpTypeFloat", ["32"])}
    storage = 0
    for op, args in defined.values():
        if (
            op != "OpVariable"
            or len(args) < 2
            or args[1] not in {"Uniform", "PushConstant", "StorageBuffer"}
        ):
            continue
        pointer, kind = args[:2]
        pointer_op, operands = defined.get(pointer, ("", []))
        if pointer_op != "OpTypePointer" or len(operands) != 2 or operands[0] != kind:
            return "expected a pointer to one block"
        block = operands[1]
        spec, members = defined.get(block, ("", []))
        if spec != "OpTypeStruct":
            return "expected a single block, not an array"
        if kind == "StorageBuffer":
            storage += 1
            if (
                len(members) != 1
                or offsets.get((block, 0)) != 0
                or members[0] not in strides
            ):
                return "expected a dense storage buffer at offset zero"
            opcode, members = defined.get(members[0], ("", []))
            if opcode != "OpTypeRuntimeArray":
                return "expected a runtime storage array"
        else:
            wanted = OFFSETS[name]
            actual = tuple(offsets.get((block, i)) for i in range(len(members)))
            if actual != wanted:
                return f"expected constant offsets {wanted}, found {actual}"
        if not members or not set(members) <= floating:
            return "expected binary32 storage and constants"
    return "" if storage == 2 else "expected two storage buffers"


def combine(records, outputs, repeats):
    """Only two complete runs establish a verdict. Keep the first failure on each side."""
    import numpy as np

    by_case = {record["case"]: record for record in records}
    for first, second in repeats.items():
        other = by_case.pop(second, None)
        if not other or first not in by_case:
            by_case.pop(first, None)
            continue
        if by_case[first]["outcome"] != "preserved":
            continue
        if other["outcome"] != "preserved":
            by_case[first] = {**other, "case": first}
        elif any(
            key not in outputs or outputs[key].shape != (THREADS,)
            for key in (first, second)
        ):
            del by_case[first]
        else:
            outputs[first] = np.concatenate((outputs[first], outputs.pop(second)))
    return by_case.values()
