"""The two rust-gpu RuntimeArray word loads. Check both compiled interfaces before dispatch."""

from __future__ import annotations

import re
from pathlib import Path

from .model import DIRECTIONS, Feature, Param, Result, Signature, Type
from .spellings import SUBSCRIPT


def _index(feature: Feature) -> bool:
    if (
        feature.language != "rust"
        or feature.category != "function"
        or feature.stage != "compute"
        or feature.group != "runtime_array"
        or feature.target
        or feature.extension
        or feature.name not in ("RuntimeArray::index", "RuntimeArray::index_mut")
        or feature.crossgl != SUBSCRIPT
    ):
        return False
    mutable = feature.name.endswith("_mut")
    receiver = Param(
        Type.other("&mut RuntimeArray<u32>" if mutable else "RuntimeArray<u32>")
    )
    return feature.signature == Signature(
        Type.other("&mut u32" if mutable else "&u32"), (receiver, Param(Type("usize")))
    ) and feature.counterpart == Signature(
        Type("uint"), (receiver, Param(Type("uint")))
    )


def accepts(result: Result) -> bool:
    return (
        _index(result.feature)
        and result.direction in DIRECTIONS
        and not result.into
        and not result.reference
        and not result.storage_offset
    )


def same_storage(feature: Feature, native, crossgl) -> bool:
    """Each index is loaded from a single u32. Only the Rust local casts it to usize."""
    output = f"-> {Type('uint')!r}"
    return (
        _index(feature) and native == ("usize", output) and crossgl == ("uint", output)
    )


def layout_error(path: Path, text: str, defined: dict, slots: tuple[int, ...]) -> str:
    """Require three individual set-zero blocks of densely packed unsigned words."""
    from tests.conformance.interface import InterfaceChanged, interface

    try:
        layout = interface(path, "spirv", 1, input_count=2, slots=slots)
    except InterfaceChanged as error:
        return str(error)
    if layout["group"] != (1, 1, 1) or layout.get("resources"):
        return "expected one lane per workgroup and no image or sampler resources"

    storage = {
        name: args[0]
        for name, (op, args) in defined.items()
        if op == "OpVariable" and args[1:2] == ["StorageBuffer"]
    }
    bound = re.findall(r"^\s*OpDecorate (%\S+) Binding (\d+)$", text, re.M)
    if len(storage) != 3 or {name for name, _ in bound} != storage.keys():
        return "expected three storage buffer variables"
    for name, binding in bound:
        label = f"storage binding {binding}"
        if re.findall(
            rf"^\s*OpDecorate {re.escape(name)} DescriptorSet (\d+)$", text, re.M
        ) != ["0"]:
            return f"{label} must be in descriptor set zero"
        op, args = defined.get(storage[name], ("", []))
        if op != "OpTypePointer" or len(args) != 2 or args[0] != "StorageBuffer":
            return f"{label} must point to a storage block"
        block = args[1]
        op, members = defined.get(block, ("", []))
        if (
            op != "OpTypeStruct"
            or len(members) != 1
            or not re.search(rf"^\s*OpDecorate {re.escape(block)} Block$", text, re.M)
            or re.findall(
                rf"^\s*OpMemberDecorate {re.escape(block)} 0 Offset (\d+)$", text, re.M
            )
            != ["0"]
        ):
            return f"{label} must contain one array at byte offset zero"
        array = members[0]
        op, elements = defined.get(array, ("", []))
        if (
            op != "OpTypeRuntimeArray"
            or len(elements) != 1
            or defined.get(elements[0]) != ("OpTypeInt", ["32", "0"])
            or re.findall(
                rf"^\s*OpDecorate {re.escape(array)} ArrayStride (\d+)$", text, re.M
            )
            != ["4"]
        ):
            return f"{label} must be a runtime array of u32 with byte stride four"
    return ""
