"""Inspect descriptor-free vertex shaders and predict their pre-rasterization positions."""

from __future__ import annotations

import re

from . import lowering

PARAMETERS = {
    "base-vertex": "BaseVertex",
    "base-instance": "BaseInstance",
    "draw-index": "DrawIndex",
}
PROBES = {
    "vertex": "stage",
    "vertex-index": "graphics",
    "instance-index": "graphics",
    **dict.fromkeys(PARAMETERS, "graphics"),
}
_INDICES = {
    "vertex-index": ("VertexIndex", "BaseVertex"),
    "instance-index": ("InstanceIndex", "BaseInstance"),
}
_PER_VERTEX = ("Position", "PointSize", "ClipDistance", "CullDistance")
_INT = (("OpTypeInt", ["32", "0"]), ("OpTypeInt", ["32", "1"]))


def route(name: str) -> str:
    if name in PARAMETERS:
        return name
    return "instance" if name == "instance-index" else "vertex"


def expected(name: str):
    """Return four clip-space positions inside an otherwise untouched image."""
    import numpy as np

    # The worker keeps four distinct attributes. A nonzero base is
    # independent of the final vertex or instance that reaches each pixel.
    row = [
        (-0.75, 0.25, 0.5, 1.0),
        (0.125, -0.375, 0.75, 1.5),
        (0.5, 0.875, 0.25, 2.0),
        (-0.25, -0.625, 1.0, 0.75),
    ]
    if name == "draw-index":
        # The indirect list shrinks from four vertices to one as DrawIndex rises.
        row.reverse()
    if name in ("base-vertex", "base-instance"):
        offsets = (0, 1, 1, 3)
    elif name in _INDICES or name == "draw-index":
        offsets = (0, 1, 2, 3)
    else:
        offsets = (0, 0, 0, 0)
    pixels = [(-11, -12, -13, -14)] * 16
    for i, (x, y, z, w) in enumerate(row):
        pixels[4 + i] = (2 * x + offsets[i], 2 * y, 2 * z, 2 * w)
    return np.asarray(pixels, dtype="<f4").reshape(-1).view("<u4")


def _vec4(type_id, definitions):
    op, args = definitions[type_id]
    return (
        op == "OpTypeVector"
        and args[1:] == ["4"]
        and definitions[args[0]] == ("OpTypeFloat", ["32"])
    )


def _per_vertex(types, definitions):
    # glslang's default output block includes PointSize and two single-element
    # arrays in newer GLSL, with just ClipDistance in GLSL 330.
    if len(types) not in (3, 4) or not _vec4(types[0], definitions):
        return False
    if definitions[types[1]] != ("OpTypeFloat", ["32"]):
        return False
    for field in types[2:]:
        op, args = definitions[field]
        if op != "OpTypeArray" or args[0] != types[1]:
            return False
        op, length = definitions[args[1]]
        if (
            op != "OpConstant"
            or length[1:] != ["1"]
            or definitions[length[0]] not in _INT
        ):
            return False
    return True


def _uses_base(name: str, language: str, origin: str) -> bool:
    # DirectX indices and GLSL's gl_InstanceID exclude the corresponding
    # base. Slang lowers each relative index to a Vulkan index minus its base.
    # Vulkan-native shaders and WGSL use inclusive indices. Keep that difference
    # visible in the interface, even though the capture draw starts at zero.
    if language == "slang":
        return True
    if name == "vertex-index":
        return origin in ("hlsl", "slang") and language in ("glsl", "rust", "spirv")
    relative = origin in ("glsl", "hlsl", "slang", "crossgl")
    if language == "glsl":
        return not relative
    return relative and language in ("rust", "spirv")


def _annotations(text):
    """Read canonical disassembly, rejecting duplicate and indirect decorations."""
    from tests.conformance.interface import InterfaceChanged

    decorations = {}
    members = {}
    definitions = {}
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "OpDecorate":
            if words[1] in decorations:
                raise InterfaceChanged("Duplicate vertex decoration")
            decorations[words[1]] = words[2:]
        elif words[0] == "OpMemberDecorate":
            key = (words[1], words[2])
            if key in members:
                raise InterfaceChanged("Duplicate vertex block member decoration")
            members[key] = words[3:]
        elif words[0].startswith(
            (
                "OpDecorate",
                "OpMemberDecorate",
                "OpGroupDecorate",
                "OpGroupMemberDecorate",
            )
        ):
            raise InterfaceChanged("Unexpected vertex decoration")
        match = lowering.DEFINITION.match(line)
        if match:
            definitions[match[1]] = (match[2], match[3].split())
    return decorations, members, definitions


def entry(
    text: str, name: str, language: str, origin: str = ""
) -> tuple[str, int, bool]:
    """Return the entry, geometry reader layout, and DrawParameters requirement."""
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) %\S+ "([^"]+)"(.*)$', text, re.M)
    if (
        len(entries) != 1
        or entries[0][0] != "Vertex"
        or re.search(r"^\s*OpExecutionMode", text, re.M)
    ):
        raise InterfaceChanged("Expected one vertex entry with no execution modes")
    _, symbol, slots = entries[0]
    decorations, members, definitions = _annotations(text)
    interface = set(slots.split())
    block_members = 0
    attributes = []
    interface_types = set()
    # -preserve-params keeps the signed BaseVertex declaration even when an
    # inclusive index uses VertexIndex directly. It must remain outside the
    # interface with no loads, and still requires DrawParameters. The CrossGL
    # template copies a whole input structure at -O0, including the relative
    # ID, before replacing its member. That base input remains active.
    retained_base = (
        name == "vertex-index"
        and language == "slang"
        and origin in ("glsl", "gles", "rust", "spirv", "wgsl")
    )
    for key, (op, words) in definitions.items():
        if op != "OpVariable" or words[1] in ("Private", "Function"):
            continue
        pointer, storage = words[:2]
        opcode, args = definitions[pointer]
        tag = decorations.pop(key, [])
        if (
            retained_base
            and key not in interface
            and storage == "Input"
            and tag == ["BuiltIn", "BaseVertex"]
            and opcode == "OpTypePointer"
            and args[0] == storage
            and definitions[args[1]] == ("OpTypeInt", ["32", "1"])
            and not any(key in operands for _, operands in definitions.values())
        ):
            attributes.append("inactive BaseVertex")
            continue
        # SPIR-V round trips may keep an unused PointSize declaration
        # outside the entry interface. Never accept an active extra output.
        if (
            language == "spirv"
            and key not in interface
            and storage == "Output"
            and tag == ["BuiltIn", "PointSize"]
            and opcode == "OpTypePointer"
            and args[0] == storage
            and definitions[args[1]] == ("OpTypeFloat", ["32"])
        ):
            continue
        if (
            key not in interface
            or opcode != "OpTypePointer"
            or args[0] != storage
            or storage not in ("Input", "Output")
        ):
            raise InterfaceChanged("Expected descriptor-free vertex inputs and outputs")
        type_id = args[1]
        interface_types.add(type_id)
        if (
            storage == "Input"
            and tag == ["Location", "0"]
            and _vec4(type_id, definitions)
        ):
            attributes.append("location 0 (vec4)")
        elif (
            storage == "Input"
            and tag[:1] == ["BuiltIn"]
            and definitions[type_id] in _INT
        ):
            attributes.append(tag[1])
        elif (
            storage == "Output"
            and tag == ["BuiltIn", "Position"]
            and _vec4(type_id, definitions)
        ):
            attributes.append("Position")
        elif (
            storage == "Output"
            and not tag
            and decorations.pop(type_id, []) == ["Block"]
        ):
            op, fields = definitions[type_id]
            if op != "OpTypeStruct" or not _per_vertex(fields, definitions):
                raise InterfaceChanged("Expected a complete gl_PerVertex output block")
            for index, built_in in enumerate(_PER_VERTEX[: len(fields)]):
                if members.pop((type_id, str(index)), []) != ["BuiltIn", built_in]:
                    raise InterfaceChanged("Unexpected gl_PerVertex member")
            attributes.append("Position")
            block_members = len(fields)
        else:
            raise InterfaceChanged("Unexpected vertex attribute or output")

    expected_attributes = ["location 0 (vec4)", "Position"]
    parameters = name in PARAMETERS
    if parameters:
        expected_attributes.append(PARAMETERS[name])
    elif name in _INDICES:
        index, base = _INDICES[name]
        expected_attributes.append(index)
        if _uses_base(name, language, origin or language):
            expected_attributes.append("inactive BaseVertex" if retained_base else base)
            parameters = True
        # rust-gpu declares the indexed profile's capability on both modules.
        if language == "rust":
            parameters = True
    # Rust and Naga retain Offset annotations on their private structures.
    # They must not decorate a block used for the vertex interface.
    extra = any(
        tag[0] != "Offset"
        or language not in ("rust", "wgsl")
        or struct in interface_types
        for (struct, _), tag in members.items()
    )
    if decorations or extra or sorted(attributes) != sorted(expected_attributes):
        raise InterfaceChanged(f"Expected vertex attributes {expected_attributes}")
    return symbol, block_members, parameters
