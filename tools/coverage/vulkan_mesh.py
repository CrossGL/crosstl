"""Check the mesh interface and prove the one-workgroup triangle draw is bounded."""

import math
import re

from . import vulkan_vertices as vertices
from .vulkan_vertices import IndirectOutput

PROBES = {
    "mesh": "stage",
    "mesh-per-primitive-output": "graphics",
    "mesh-primitive-id": "graphics",
}
_NAMED = {"crossgl", "hlsl", "slang"}
_MODES = [
    "LocalSize 1 1 1",
    "OutputPrimitivesEXT 1",
    "OutputTrianglesEXT",
    "OutputVertices 3",
]
_PRIMITIVE = ("PrimitiveId", "Layer", "ViewportIndex", "CullPrimitiveEXT")


def named_color(name, origin):
    return name == "mesh-per-primitive-output" and origin in _NAMED


def location(name, origin, language):
    """COLOR0 uses CrossGL location 13. Explicit numeric locations stay at zero.

    DXC and Slang number the single primitive varying at zero. Also require the
    source semantic in those two languages so renumbering cannot hide a change.
    """
    if named_color(name, origin) and language not in _NAMED:
        return 13
    return 0


def semantics(code, name, origin):
    fields = re.findall(r"\bFLOAT4\s+\w+\s*:\s*(\w+)", code.upper())
    wanted = ["SV_POSITION"]
    if name == "mesh-per-primitive-output":
        wanted.append("COLOR0" if named_color(name, origin) else "TEXCOORD0")
    return sorted(fields) == sorted(wanted)


def _int(key, definitions):
    """Allow the direct emitter's bitcast of a signed 32-bit literal."""
    op, args = definitions[key]
    if op == "OpBitcast" and definitions[args[0]] in vertices._INT:
        op, args = definitions[args[1]]
    if op != "OpConstant" or definitions[args[0]] not in vertices._INT:
        raise IndirectOutput("Expected a constant mesh index or count")
    return int(args[1])


def _values(key, definitions):
    op, args = definitions[key]
    if op not in ("OpConstantComposite", "OpCompositeConstruct"):
        raise IndirectOutput("Expected literal mesh components")
    return args[1:]


def _block(element, definitions, decorations, members, per_primitive):
    """Recognize the GLSL built-in blocks and the direct emitter's position block."""
    from tests.conformance.interface import InterfaceChanged

    fields = definitions[element][1]
    if decorations.pop(element, []) != ["Block"]:
        raise InterfaceChanged("Expected a mesh output block")
    if fields and vertices._vec4(fields[0], definitions):
        if len(fields) != 1 and not vertices._per_vertex(fields, definitions):
            raise InterfaceChanged("Unexpected mesh vertex block")
        names = vertices._PER_VERTEX[: len(fields)]
    else:
        if (
            len(fields) != 4
            or any(definitions[item] not in vertices._INT for item in fields[:3])
            or definitions[fields[3]][0] != "OpTypeBool"
        ):
            raise InterfaceChanged("Unexpected mesh primitive block")
        names = _PRIMITIVE
    for i, name in enumerate(names):
        target = (element, str(i))
        if members.pop(target, []) != ["BuiltIn", name]:
            raise InterfaceChanged("Unexpected mesh block member")
        if names == _PRIMITIVE:
            if target not in per_primitive:
                raise InterfaceChanged("Missing per-primitive mesh member")
            per_primitive.remove(target)
    return names[0]


def _outputs(
    name, location, interface, definitions, decorations, members, per_primitive
):
    """Map each output to its mandatory complete stores, including array and member indices."""
    from tests.conformance.interface import InterfaceChanged

    needed = {"Position", "PrimitiveTriangleIndicesEXT"}
    if name != "mesh":
        needed.add("PrimitiveId" if name == "mesh-primitive-id" else "Color")
    writes = {}
    for key, (op, args) in definitions.items():
        if op != "OpVariable" or args[1] == "Function":
            continue
        pointer, storage = args[:2]
        if (
            key not in interface
            or storage not in ("Output", "Private")
            or len(args) != 2
        ):
            raise InterfaceChanged(
                "Expected a descriptor-free mesh stage without a task payload"
            )
        interface.remove(key)
        array = definitions[pointer][1][1]
        opcode, fields = definitions[array]
        if opcode != "OpTypeArray":
            raise InterfaceChanged("Expected mesh output arrays")
        element, length = fields
        count = _int(length, definitions)
        if storage == "Private":
            # Direct SPIR-V mirrors stores in private arrays. Bound their indices
            # as well and never let them satisfy an actual output write.
            if count not in (1, 3):
                raise IndirectOutput("Unexpected mesh shadow length")
            continue
        block = definitions[element][0] == "OpTypeStruct"
        if block:
            role = _block(element, definitions, decorations, members, per_primitive)
        else:
            tag = decorations.pop(key, [])
            if tag == ["Location", str(location)]:
                role = "Color"
            elif tag[:1] == ["BuiltIn"]:
                role = tag[1]
            else:
                raise InterfaceChanged("Unexpected mesh primitive location")
            if role in ("PrimitiveId", "Color"):
                if (key,) not in per_primitive:
                    raise InterfaceChanged("Missing per-primitive mesh output")
                per_primitive.remove((key,))
            if role in ("Position", "Color") and not vertices._vec4(
                element, definitions
            ):
                raise InterfaceChanged("Expected four float mesh components")
            if role == "PrimitiveId" and definitions[element] not in vertices._INT:
                raise InterfaceChanged("Expected a 32-bit primitive ID")
        if role not in needed or count != (3 if role == "Position" else 1):
            raise InterfaceChanged("Unexpected mesh output or array size")
        needed.remove(role)
        for index in range(count):
            writes[key, (index, 0) if block else (index,)] = role
    if interface or needed or decorations or members or per_primitive:
        raise InterfaceChanged("Incomplete or additional mesh interface")
    return writes


def _value(role, value, definitions):
    if role == "PrimitiveTriangleIndicesEXT":
        indices = [_int(i, definitions) for i in _values(value, definitions)]
        if len(indices) != 3 or not all(0 <= index < 3 for index in indices):
            raise IndirectOutput("Mesh indices must select the three supplied vertices")
    elif role == "PrimitiveId":
        _int(value, definitions)
    else:
        for key in _values(value, definitions):
            op, args = definitions[key]
            # spirv-dis writes infinities and NaNs as hexadecimal literals.
            if (
                op != "OpConstant"
                or "x" in args[1].lower()
                or not math.isfinite(float(args[1]))
            ):
                raise IndirectOutput("Expected finite literal mesh output components")


def _writes(text, entry_id, definitions, writes):
    """Accept straight-line bodies, including DXC's single unconditional forwarding call."""
    bodies = dict(
        re.findall(
            r"^\s*(%\w+) = OpFunction [^\n]*\n(.*?)OpFunctionEnd", text, re.M | re.S
        )
    )
    for function in bodies.values():
        if function.count("OpLabel") != 1 or function.count("OpReturn") != 1:
            raise IndirectOutput("Expected a single block for each mesh function")
    body = bodies[entry_id]
    call = re.search(r"^.*= OpFunctionCall %\w+ (%\w+).*$", body, re.M)
    if call:
        body = body[: call.start()] + bodies[call[1]] + body[call.end() :]
    # Only direct literal stores are valid. Private shadow arrays written
    # alongside an output are checked for bounds but do not count as outputs.
    started = False
    for line in body.splitlines():
        words = line.split()
        if not words:
            continue
        op, *args = words[2:] if words[0].startswith("%") else words
        if op in (
            "OpLabel",
            "OpReturn",
            "OpVariable",
            "OpFunctionParameter",
            "OpCompositeConstruct",
            "OpBitcast",
        ):
            continue
        if op == "OpLoad":
            # DXC loads unused temporary parameters in the entry wrapper.
            target, pointer = definitions[args[1]]
            if target == "OpVariable" and pointer[1] == "Function" and call:
                continue
        if op == "OpSetMeshOutputsEXT":
            if started or [_int(i, definitions) for i in args] != [3, 1]:
                raise IndirectOutput(
                    "Expected one mesh output count of three vertices and one primitive"
                )
            started = True
        elif op in ("OpAccessChain", "OpInBoundsAccessChain"):
            pointer, indices = args[1], tuple(_int(i, definitions) for i in args[2:])
            base, variable = definitions[pointer]
            if base == "OpVariable" and variable[1] == "Private":
                array = definitions[variable[0]][1][1]
                count = _int(definitions[array][1][1], definitions)
                if len(indices) == 1 and 0 <= indices[0] < count:
                    continue
            if (pointer, indices) not in writes:
                raise IndirectOutput("Indirect, out-of-bounds or partial mesh write")
        elif op == "OpStore" and started:
            dest, value = args[:2]
            chain, access = definitions[dest]
            if chain not in ("OpAccessChain", "OpInBoundsAccessChain"):
                raise IndirectOutput("Expected indexed mesh writes")
            pointer = access[1]
            if definitions[pointer][1][1] == "Private":
                continue
            indices = tuple(_int(i, definitions) for i in access[2:])
            role = writes.pop((pointer, indices), None)
            if not role:
                raise IndirectOutput("Repeated or unexpected mesh write")
            _value(role, value, definitions)
        else:
            raise IndirectOutput("Expected unconditional mesh output stores")
    if writes:
        raise IndirectOutput("Missing a complete mesh output write")


def entry(text, name, location):
    """Check only the validated canonical module about to be submitted."""
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) (%\S+) "([^"]+)"(.*)$', text, re.M)
    if len(entries) != 1 or entries[0][0] != "MeshEXT":
        raise InterfaceChanged("Expected one mesh shader")
    _, entry_id, symbol, slots = entries[0]
    modes = re.findall(r"^\s*OpExecutionMode(?:Id)? %\w+ (.+)$", text, re.M)
    if sorted(modes) != _MODES:
        raise IndirectOutput("Expected one invocation emitting at most one triangle")
    per_primitive = set()
    decorations, members, definitions = vertices._annotations(
        text, per_primitive=per_primitive
    )
    # WorkgroupSize takes precedence over LocalSize when both are present.
    for key, tag in list(decorations.items()):
        if tag == ["BuiltIn", "WorkgroupSize"]:
            if [_int(i, definitions) for i in _values(key, definitions)] != [1, 1, 1]:
                raise IndirectOutput("Expected a single mesh invocation")
            del decorations[key]
    required = _outputs(
        name,
        location,
        set(slots.split()),
        definitions,
        decorations,
        members,
        per_primitive,
    )
    _writes(text, entry_id, definitions, required)
    return symbol
