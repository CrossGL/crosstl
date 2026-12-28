"""The GLSL ES compute probes that explicitly require Vulkan.

Bind the reflected SPIR-V only after checking the probe's ABI. Otherwise
moving a uniform to another set could pass because the Vulkan host follows
the shader to its new binding. No ES context can establish this result.
"""

from __future__ import annotations

import re
from pathlib import Path

from .model import DIRECTIONS, Result

THREADS = 64
SHARED_SAMPLER = "shared-sampler"
# At coordinate y = 0.5, the original texture pair gives the same result
# for a.x + b.y and b.x + a.y. Patterns five and six distinguish the orders.
SECOND_SEED = 5
# The descriptor-set probe reads scale alone, both push blocks also read bias.
OFFSETS = {
    "push-constant": (0, 4),
    "push-constant-offset": (16, 20),
    "descriptor-set": (0,),
}


# The first dispatch uses the module default. The second supplies this
# independently typed value to Vulkan at pipeline creation, without recompiling.
GROUP_X = "specialization-workgroup-size"
SPECIALIZATIONS = {
    GROUP_X: 4,
    "specialization-constant": 5,
    "specialization-constant-bool": False,
    "specialization-constant-expression": 5,
    "specialization-constant-float": -2.25,
    "specialization-constant-in-helper": 5,
    "specialization-constant-vector": 5,
    "specialization-array-size": 6,
}


def specialization_words(name, inputs, overridden):
    """Evaluate the two fixture contracts directly on exact binary32 inputs."""
    import numpy as np

    if name == GROUP_X:
        expected = inputs * (4 if overridden else 1)
    elif name == "specialization-constant-bool":
        expected = inputs if overridden else -inputs
    elif name == "specialization-constant-float":
        expected = inputs * (-2.25 if overridden else 1.5)
    elif name == "specialization-array-size":
        count = 6 if overridden else 4
        expected = inputs * count + count
    else:
        scale = 5 if overridden else 3
        if name == "specialization-constant-expression":
            scale = 2 * scale + 1
        elif name == "specialization-constant-vector":
            scale += 1
        expected = inputs * scale
        if name == "specialization-constant-in-helper":
            expected += 1
    return expected.view(np.uint32)


def accepts(result: Result) -> bool:
    """Rows with a Vulkan target and a host oracle, never ordinary ES kernels or pairs."""
    feature = result.feature
    return (
        feature.language == "gles"
        and feature.target == "vulkan"
        and feature.stage == "compute"
        and (
            (feature.category == "compute" and feature.name in SPECIALIZATIONS)
            or (
                feature.category == "resource"
                and (feature.name in OFFSETS or feature.name == SHARED_SAMPLER)
            )
        )
        and feature.signature is None
        and not feature.extension
        and result.direction in DIRECTIONS
        and not result.into
        and not result.reference
    )


def sample_words(coordinates, seed):
    """The nearest repeated texels of two RGBA32F images at LOD zero."""
    import numpy as np

    from tests.conformance import glsl_resources

    width, height = glsl_resources.extents("2D", 0)
    x = np.floor(np.mod(coordinates, 1) * width).astype(int)
    record = {"dimension": "2D", "format": "rgba32f"}

    def channel(index):
        data = glsl_resources.texels(record, seed + index)
        image = np.frombuffer(data, "<f4").reshape(height, width, 4)
        return image[height // 2, x, index]

    return (channel(0) + channel(1)).view(np.uint32)


def _sampler_layout(resources, output: bool) -> str:
    from tests.conformance.vulkan_resources import SAMPLED, SAMPLER

    # Each native source explicitly places the sampler at 5. The independent
    # CrossGL output allocates it immediately after the two storage buffers.
    sampler = 2 if output else 5
    expected = {(SAMPLED, 3), (SAMPLED, 4), (SAMPLER, sampler)}
    if (
        len(resources) != 3
        or {(r["type"], r["binding"]) for r in resources} != expected
    ):
        return f"expected separate sampled images at 3 and 4 and a shared sampler at {sampler}"
    for record in resources:
        if record["set"] != 0 or record["count"] != 1 or record.get("compares"):
            return "expected single, non-comparison descriptors in set zero"
        if record["type"] == SAMPLED and (
            record["dimension"] != "2D"
            or record["format"] != "rgba32f"
            or record["ordinal"] != record["binding"] - 3
        ):
            return "expected two RGBA32F textures in binding order"
    return ""


def _shared_layout(name, text, defined):
    """Never increase the loop bound on a fixed or independently sized tile."""
    shared = [
        args[0]
        for op, args in defined.values()
        if op == "OpVariable" and args[1] == "Workgroup"
    ]
    arrays = [key for key, (op, _) in defined.items() if op == "OpTypeArray"]
    if name != "specialization-array-size":
        return not shared and not arrays
    if len(shared) != 1 or len(arrays) != 1:
        return False
    # The interface check already proved there is exactly one signed ID 0.
    element, length = defined[arrays[0]][1]
    return (
        defined[shared[0]] == ("OpTypePointer", ["Workgroup", arrays[0]])
        and defined[element] == ("OpTypeFloat", ["32"])
        and re.search(rf"^\s*OpDecorate {re.escape(length)} SpecId 0$", text, re.M)
        is not None
        and defined[length][1][1] == "4"
    )


def layout_error(
    name: str, path: Path, text: str, defined: dict, *, output: bool
) -> str:
    """Check decorations on the compiled blocks, independent of source or debug names."""
    from tests.conformance.interface import InterfaceChanged, interface

    if not re.search(r"^\s*OpSource ESSL (?:310|320)$", text, re.M):
        return "expected a GLSL ES compute module"
    try:
        layout = interface(
            path,
            "spirv",
            1,
            constants=name in OFFSETS,
            spec_id_zero=SPECIALIZATIONS.get(name),
            specialize_group_x=name == GROUP_X,
        )
    except InterfaceChanged as error:
        return str(error)
    if name in SPECIALIZATIONS and not _shared_layout(name, text, defined):
        return "unexpected shared storage for the specialization"
    group = SPECIALIZATIONS[GROUP_X] if name == GROUP_X else 1
    if layout["group"] != (group, 1, 1):
        return f"expected {group} invocations per workgroup"
    if name == SHARED_SAMPLER:
        error = _sampler_layout(layout.get("resources", []), output)
        if error:
            return error
    elif layout.get("resources"):
        return "expected no image or sampler resources"
    expected = None
    if name in OFFSETS:
        expected = (
            {"kind": "uniform", "set": 1, "slot": 3}
            if name == "descriptor-set"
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
            wanted = OFFSETS.get(name, ())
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
