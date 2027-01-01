"""Inspect descriptor-free vertex shaders and predict their pre-rasterization positions."""

from __future__ import annotations

import re

from . import lowering

PARAMETERS = {
    "base-vertex": "BaseVertex",
    "base-instance": "BaseInstance",
    "draw-index": "DrawIndex",
}
EXTRA = {
    "point-size": "PointSize",
    "clip-distance": "ClipDistance",
    "cull-distance": "CullDistance",
}
PROBES = {
    "vertex": "stage",
    "invariant-position": "graphics",
    "vertex-index": "graphics",
    "instance-index": "graphics",
    **dict.fromkeys(PARAMETERS, "graphics"),
    **dict.fromkeys(EXTRA, "graphics"),
}
_INDICES = {
    "vertex-index": ("VertexIndex", "BaseVertex"),
    "instance-index": ("InstanceIndex", "BaseInstance"),
}
_PER_VERTEX = ("Position", "PointSize", "ClipDistance", "CullDistance")
_INT = (("OpTypeInt", ["32", "0"]), ("OpTypeInt", ["32", "1"]))


# The worker keeps four distinct attributes. A nonzero base is
# independent of the final vertex or instance that reaches each pixel.
POSITIONS = (
    (-0.75, 0.25, 0.5, 1.0),
    (0.125, -0.375, 0.75, 1.5),
    (0.5, 0.875, 0.25, 2.0),
    (-0.25, -0.625, 1.0, 0.75),
)


def route(name: str) -> str:
    if name in PARAMETERS or name in EXTRA:
        return name
    return "instance" if name == "instance-index" else "vertex"


def expected(name: str):
    """Return four clip-space positions, optional scalar results and untouched pixels."""
    import numpy as np

    row = list(POSITIONS)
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
        if name in EXTRA:
            pixels[8 + i] = (2 if name == "point-size" else x, -3, -5, -7)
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
    return all(_distance_array(field, definitions) for field in types[2:])


def _distance_array(field, definitions):
    op, args = definitions[field]
    if op != "OpTypeArray" or definitions[args[0]] != ("OpTypeFloat", ["32"]):
        return False
    op, length = definitions[args[1]]
    return op == "OpConstant" and length[1:] == ["1"] and definitions[length[0]] in _INT


class IndirectOutput(Exception):
    """The probe does not use the straight-line output store the reader can prove."""


def _output_index(key, definitions):
    op, args = definitions[key]
    if op == "OpConstant":
        return args[1]
    # DXC can add a literal base and element offset for SV_ClipDistance
    # and SV_CullDistance, even when both are zero.
    if (
        op == "OpIAdd"
        and len(args) == 3
        and definitions[args[0]] in _INT
        and all(
            definitions[operand] == ("OpConstant", [args[0], "0"])
            for operand in args[1:]
        )
    ):
        return "0"
    raise IndirectOutput("Indirect shader output index")


def require_write(text, definitions, entry, slot, member, kind):
    """Require a straight-line store, including the member index for gl_PerVertex.

    The block can declare built-ins that the vertex stage never writes. Likewise,
    a stencil output with no store leaves its replacement value undefined.
    """
    from tests.conformance.interface import InterfaceChanged

    match = re.search(
        rf"^\s*{re.escape(entry)} = OpFunction .*?OpFunctionEnd", text, re.M | re.S
    )
    if match is None:
        raise InterfaceChanged("Missing shader entry body")
    body = match[0]
    if re.search(r"\bOp(BranchConditional|Switch|LoopMerge)\b", body):
        raise IndirectOutput("Conditional shader output")
    # A standalone array can be written as a whole or at index zero.
    required = [] if member is None else [str(member)]
    written = False
    for target, value in re.findall(r"^\s*OpStore (%\S+) (%\S+)", body, re.M):
        op, args = definitions[target]
        indices = []
        while op in ("OpAccessChain", "OpInBoundsAccessChain"):
            indices = args[2:] + indices
            target = args[1]
            op, args = definitions[target]
        if target != slot:
            continue
        path = [_output_index(i, definitions) for i in indices]
        if not indices and member is not None:
            raise IndirectOutput("Whole vertex block store")
        if path == required or (
            kind in ("ClipDistance", "CullDistance") and path == required + ["0"]
        ):
            written = definitions[value][0] != "OpUndef"
        elif kind == "Position" and path[: len(required)] == required:
            raise IndirectOutput("Partial position write")
    if written:
        return
    if re.search(r"\bOp(FunctionCall|CopyObject|CopyMemory|Phi)\b", body):
        raise IndirectOutput(f"Could not verify a direct {kind} output")
    raise InterfaceChanged(f"Expected a shader write to {kind}")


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


def _annotations(text, *, patches=None, per_primitive=None, invariants=None):
    """Read canonical disassembly, rejecting duplicate and indirect decorations."""
    from tests.conformance.interface import InterfaceChanged

    decorations = {}
    members = {}
    definitions = {}
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        if (
            per_primitive is not None
            and words[0] in ("OpDecorate", "OpMemberDecorate")
            and words[-1] == "PerPrimitiveEXT"
        ):
            target = tuple(words[1:-1])
            if target in per_primitive:
                raise InterfaceChanged("Duplicate per-primitive decoration")
            per_primitive.add(target)
            continue
        if (
            invariants is not None
            and words[0] in ("OpDecorate", "OpMemberDecorate")
            and words[-1] == "Invariant"
        ):
            target = tuple(words[1:-1])
            if target in invariants:
                raise InterfaceChanged("Duplicate Invariant decoration")
            invariants.add(target)
            continue
        if words[0] == "OpDecorate":
            if patches is not None and words[2:] == ["Patch"]:
                if words[1] in patches:
                    raise InterfaceChanged("Duplicate patch decoration")
                patches.add(words[1])
                continue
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

    entries = re.findall(r'^\s*OpEntryPoint (\w+) (%\S+) "([^"]+)"(.*)$', text, re.M)
    if (
        len(entries) != 1
        or entries[0][0] != "Vertex"
        or re.search(r"^\s*OpExecutionMode", text, re.M)
    ):
        raise InterfaceChanged("Expected one vertex entry with no execution modes")
    _, entry_id, symbol, slots = entries[0]
    # Invariant must decorate exactly the Position this entry writes.
    invariants = set() if name == "invariant-position" else None
    decorations, members, definitions = _annotations(text, invariants=invariants)
    interface = set(slots.split())
    block_members = 0
    extra = EXTRA.get(name)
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
            if invariants is not None and invariants != {(key,)}:
                raise InterfaceChanged("Expected an invariant Position output")
            if extra or invariants is not None:
                require_write(text, definitions, entry_id, key, None, "Position")
            attributes.append("Position")
        elif storage == "Output" and extra and tag == ["BuiltIn", extra]:
            if extra == "PointSize":
                if definitions[type_id] != ("OpTypeFloat", ["32"]):
                    raise InterfaceChanged("Expected a scalar float point size")
            elif not _distance_array(type_id, definitions):
                raise InterfaceChanged(f"Expected one float for {extra}")
            elif language == "wgsl" and decorations.get(type_id) == [
                "ArrayStride",
                "4",
            ]:
                # Naga records a tightly packed element stride for this output array.
                del decorations[type_id]
            require_write(text, definitions, entry_id, key, None, extra)
            attributes.append(extra)
        elif (
            storage == "Output"
            and not tag
            and decorations.pop(type_id, []) == ["Block"]
        ):
            op, fields = definitions[type_id]
            if op != "OpTypeStruct" or not _per_vertex(fields, definitions):
                raise InterfaceChanged("Expected a complete gl_PerVertex output block")
            interface_types.update(fields)
            for index, built_in in enumerate(_PER_VERTEX[: len(fields)]):
                if members.pop((type_id, str(index)), []) != ["BuiltIn", built_in]:
                    raise InterfaceChanged("Unexpected gl_PerVertex member")
            attributes.append("Position")
            block_members = len(fields)
            if invariants is not None:
                if invariants != {(type_id, "0")}:
                    raise InterfaceChanged("Expected invariant gl_PerVertex.Position")
                require_write(text, definitions, entry_id, key, 0, "Position")
            if extra and extra in _PER_VERTEX[:block_members]:
                require_write(text, definitions, entry_id, key, 0, "Position")
                require_write(
                    text, definitions, entry_id, key, _PER_VERTEX.index(extra), extra
                )
                attributes.append(extra)
        else:
            raise InterfaceChanged("Unexpected vertex attribute or output")

    expected_attributes = ["location 0 (vec4)", "Position"]
    if extra:
        expected_attributes.append(extra)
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
    if language == "rust" and extra in ("ClipDistance", "CullDistance"):
        # rust-gpu may keep a separate local [f32; 1] when unpacking a
        # returned structure. This layout never applies to stage IO.
        for key, tag in list(decorations.items()):
            if (
                key not in interface_types
                and tag == ["ArrayStride", "4"]
                and _distance_array(key, definitions)
            ):
                del decorations[key]
    unknown_layout = any(
        tag[0] != "Offset"
        or language not in ("rust", "wgsl")
        or struct in interface_types
        for (struct, _), tag in members.items()
    )
    if (
        decorations
        or unknown_layout
        or sorted(attributes) != sorted(expected_attributes)
    ):
        raise InterfaceChanged(f"Expected vertex attributes {expected_attributes}")
    return symbol, block_members, parameters
