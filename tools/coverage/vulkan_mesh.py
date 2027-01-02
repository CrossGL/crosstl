"""Check the mesh interface and prove each workgroup emits at most one primitive."""

import math
import re
from typing import NamedTuple

from . import vulkan_vertices as vertices
from .vulkan_vertices import IndirectOutput

CULL = "mesh-cull-primitive"
LOCAL = "mesh-local-invocation-index"
WITH_CONTROL = (CULL, LOCAL)
PROBES = {
    LOCAL: "graphics",
    CULL: "graphics",
    "mesh": "stage",
    "mesh-per-primitive-output": "graphics",
    "mesh-primitive-id": "graphics",
    "mesh-layer": "graphics",
    "mesh-viewport-index": "graphics",
    "mesh-workgroup-id": "graphics",
    "mesh-task-payload": "graphics",
    "mesh-output-lines": "graphics",
    "mesh-output-points": "graphics",
}
_PRIMITIVE_ROLE = {
    CULL: "CullPrimitiveEXT",
    "mesh-per-primitive-output": "Color",
    "mesh-primitive-id": "PrimitiveId",
    "mesh-layer": "Layer",
    "mesh-viewport-index": "ViewportIndex",
}
_NAMED = {"crossgl", "hlsl", "slang"}


class _Topology(NamedTuple):
    mode: str
    indices: str
    vertices: int


_TRIANGLES = _Topology("OutputTrianglesEXT", "PrimitiveTriangleIndicesEXT", 3)
_TOPOLOGIES = {
    "mesh-output-lines": _Topology("OutputLinesEXT", "PrimitiveLineIndicesEXT", 2),
    "mesh-output-points": _Topology("OutputPoints", "PrimitivePointIndicesEXT", 1),
}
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
    return names


def _outputs(
    name, location, interface, definitions, decorations, members, per_primitive
):
    """Map each output to its mandatory complete stores, including array and member indices."""
    from tests.conformance.interface import InterfaceChanged

    topology = _TOPOLOGIES.get(name, _TRIANGLES)
    needed = {"Position", topology.indices}
    primitive = _PRIMITIVE_ROLE.get(name)
    if primitive:
        needed.add(primitive)
    writes = {}
    group = None
    for key, (op, args) in definitions.items():
        if op != "OpVariable" or args[1] == "Function":
            continue
        pointer, storage = args[:2]
        if (
            key not in interface
            or storage not in ("Output", "Private", "Input", "TaskPayloadWorkgroupEXT")
            or len(args) != 2
        ):
            raise InterfaceChanged("Expected a descriptor-free mesh stage")
        interface.remove(key)
        array = definitions[pointer][1][1]
        opcode, fields = definitions[array]
        if storage == "TaskPayloadWorkgroupEXT":
            if (
                name != "mesh-task-payload"
                or group is not None
                or opcode != "OpTypeStruct"
                or len(fields) != 1
                or definitions[fields[0]] != ("OpTypeInt", ["32", "0"])
            ):
                raise InterfaceChanged("Expected one mesh task payload with one uint")
            group = key
            continue
        if storage == "Input":
            if name == LOCAL:
                if (
                    group
                    or decorations.pop(key, []) != ["BuiltIn", "LocalInvocationIndex"]
                    or definitions[array] != ("OpTypeInt", ["32", "0"])
                ):
                    raise InterfaceChanged(
                        "Expected one uint mesh LocalInvocationIndex"
                    )
                group = key
                continue
            if (
                name != "mesh-workgroup-id"
                or group is not None
                or decorations.pop(key, []) != ["BuiltIn", "WorkgroupId"]
                or opcode != "OpTypeVector"
                or fields[1:] != ["3"]
                or definitions[fields[0]] != ("OpTypeInt", ["32", "0"])
            ):
                raise InterfaceChanged("Expected only one uint3 mesh WorkgroupId")
            group = key
            continue
        if opcode != "OpTypeArray":
            raise InterfaceChanged("Expected mesh output arrays")
        element, length = fields
        count = _int(length, definitions)
        if storage == "Private":
            # Direct SPIR-V mirrors stores in private arrays. Bound their indices
            # as well and never let them satisfy an actual output write.
            if count not in (1, topology.vertices):
                raise IndirectOutput("Unexpected mesh shadow length")
            continue
        block = definitions[element][0] == "OpTypeStruct"
        if block:
            # glslang includes all built-in fields in gl_MeshPerPrimitiveEXT.
            # Only the member named by this probe can supply the observed value.
            names = _block(element, definitions, decorations, members, per_primitive)
            role = primitive if names == _PRIMITIVE else "Position"
            if role not in names:
                raise InterfaceChanged("Unexpected mesh primitive block")
        else:
            tag = decorations.pop(key, [])
            if tag == ["Location", str(location)]:
                role = "Color"
            elif tag[:1] == ["BuiltIn"]:
                role = tag[1]
            else:
                raise InterfaceChanged("Unexpected mesh primitive location")
            if role in _PRIMITIVE_ROLE.values():
                if (key,) not in per_primitive:
                    raise InterfaceChanged("Missing per-primitive mesh output")
                per_primitive.remove((key,))
            if role in ("Position", "Color") and not vertices._vec4(
                element, definitions
            ):
                raise InterfaceChanged("Expected four float mesh components")
            if role == "CullPrimitiveEXT":
                if definitions[element][0] != "OpTypeBool":
                    raise InterfaceChanged("Expected a boolean cull flag")
            elif role in _PRIMITIVE and definitions[element] not in vertices._INT:
                raise InterfaceChanged("Expected a 32-bit mesh primitive output")
        if role not in needed or count != (
            topology.vertices if role == "Position" else 1
        ):
            raise InterfaceChanged("Unexpected mesh output or array size")
        needed.remove(role)
        for index in range(count):
            path = (index, names.index(role)) if block else (index,)
            writes[key, path] = role
    if interface or needed or decorations or members or per_primitive:
        raise InterfaceChanged("Incomplete or additional mesh interface")
    if name == LOCAL and group is None:
        raise InterfaceChanged("Missing mesh LocalInvocationIndex")
    if name == "mesh-task-payload" and group is None:
        raise InterfaceChanged("Missing the required mesh task payload")
    return writes, group


def _value(role, value, definitions, group_x, topology):
    if role == topology.indices:
        count = topology.vertices
        indices = [value] if count == 1 else _values(value, definitions)
        if len(indices) != count or not all(
            0 <= _int(i, definitions) < count for i in indices
        ):
            raise IndirectOutput("Mesh indices must select the supplied vertices")
    elif role == "CullPrimitiveEXT":
        if definitions[value][0] not in ("OpConstantTrue", "OpConstantFalse"):
            raise IndirectOutput("Expected a literal cull flag")
    elif role == "LineIndex":
        if _int(value, definitions) not in (0, 1):
            raise IndirectOutput("Line index must select one of the supplied vertices")
    elif role == "PrimitiveId":
        _int(value, definitions)
    elif role in ("Layer", "ViewportIndex"):
        if _int(value, definitions) not in (0, 1):
            raise IndirectOutput(
                "Mesh output must select an available layer or viewport"
            )
    else:
        literals = []
        for component, key in enumerate(_values(value, definitions)):
            if component == 0 and key in group_x:
                continue
            op, args = definitions[key]
            # spirv-dis writes infinities and NaNs as hexadecimal literals.
            if (
                op != "OpConstant"
                or "x" in args[1].lower()
                or not math.isfinite(float(args[1]))
            ):
                raise IndirectOutput("Expected finite literal mesh output components")
            if topology != _TRIANGLES:
                literals.append(float(args[1]))
        # The point and line reader measures rasterization inside the clip
        # volume. It cannot establish a reference for a clipped primitive.
        if literals:
            x, y, z, w = literals
            if w <= 0 or abs(x) > w or abs(y) > w or not 0 <= z <= w:
                raise IndirectOutput(
                    "Expected mesh point or line inside the clip volume"
                )


def _cull_triangle(role, index, value, definitions):
    """Require identical geometry even when the cull flag hides all vertices."""
    if role == "Position":
        coordinates = tuple(
            float(definitions[i][1][1]) for i in _values(value, definitions)
        )
        if coordinates != ((0, 0, 0, 1), (1, 0, 0, 1), (0, 1, 0, 1))[index]:
            raise IndirectOutput("Unexpected mesh culling triangle position")
    elif role == _TRIANGLES.indices:
        if [_int(i, definitions) for i in _values(value, definitions)] != [0, 1, 2]:
            raise IndirectOutput("Unexpected mesh culling triangle indices")


class _MeshInput:
    """Trace the three WorkgroupId uints or the one uint in a task payload.

    DXC forwards a local copy to its one unconditional call. Direct SPIR-V
    may use the same copy in the entry function. No array index or primitive
    output can depend on this value.
    """

    def __init__(self, slot, arguments, converter, definitions):
        self.members = 1 if definitions[slot][1][1] == "TaskPayloadWorkgroupEXT" else 3
        self.converter = converter
        self.temporary = None
        self.arguments = arguments
        self.vectors = {slot}
        self.components = set()
        self.loads = set()
        self.scalars = set()
        self.coordinates = set()

    def consume(self, key, op, args, definitions):
        if op == "OpFunctionParameter" and self.arguments.get(key) in self.vectors:
            self.vectors.add(key)
        elif op == "OpLoad" and args[1] in self.vectors:
            self.loads.add(key)
        elif op == "OpStore" and args[1] in self.loads:
            target, variable = definitions[args[0]]
            if (
                target != "OpVariable"
                or variable[1:] != ["Function"]
                or args[0] in self.vectors
            ):
                raise IndirectOutput("Expected one direct copy of the mesh input")
            self.vectors.add(args[0])
        elif (
            op in ("OpAccessChain", "OpInBoundsAccessChain") and args[1] in self.vectors
        ):
            if len(args) != 3 or not 0 <= _int(args[2], definitions) < self.members:
                raise IndirectOutput("Mesh input component is out of bounds")
            self.components.add(key)
        elif op == "OpLoad" and args[1] in self.components:
            self.scalars.add(key)
        elif op == "OpCompositeExtract" and args[1] in self.loads:
            if len(args) != 3 or args[2] not in ("0", "1", "2")[: self.members]:
                raise IndirectOutput("Mesh input component is out of bounds")
            self.scalars.add(key)
        elif self.converter and op == "OpStore" and args[1] in self.scalars:
            target, variable = definitions[args[0]]
            if target != "OpVariable" or variable[1:] != ["Function"] or self.temporary:
                raise IndirectOutput(
                    "Expected one local copy of the mesh input component"
                )
            self.temporary = args[0]
        elif (
            self.converter
            and op == "OpFunctionCall"
            and args[1:] == [self.converter, self.temporary]
        ):
            self.coordinates.add(key)
            self.converter = None
        elif op == "OpConvertUToF" and args[1] in self.scalars:
            self.coordinates.add(key)
        else:
            return False
        return True


def _functions(text):
    return dict(
        re.findall(
            r"^\s*(%\w+) = OpFunction [^\n]*\n(.*?)OpFunctionEnd", text, re.M | re.S
        )
    )


def _writes(text, entry_id, definitions, writes, group, language, topology):
    """Accept straight-line bodies, including DXC's single unconditional forwarding call."""
    bodies = _functions(text)
    body = bodies[entry_id]
    arguments = {}
    converter = None
    call = re.search(r"^.*= OpFunctionCall %\w+ (%\w+)(.*)$", body, re.M)
    if call:
        target = bodies[call[1]]
        params = re.findall(r"^\s*(%\w+) = OpFunctionParameter ", target, re.M)
        arguments = dict(zip(params, call[2].split()))
        body = body[: call.start()] + target + body[call.end() :]
        # DXC at -O0 keeps the generated uint-to-float conversion out of line.
        # The mesh wrapper and output stores must still be straight-line code.
        if group and language == "hlsl" and len(bodies) == 3 and call[1] != entry_id:
            from . import vulkan_mesh_conversion

            (converter,) = bodies.keys() - {entry_id, call[1]}
            vulkan_mesh_conversion.check(bodies.pop(converter), definitions)
    for function in bodies.values():
        if function.count("OpLabel") != 1 or function.count("OpReturn") != 1:
            raise IndirectOutput("Expected a single block for each mesh function")
    ids = _MeshInput(group, arguments, converter, definitions) if group else None
    # Only complete direct stores are valid. Private shadow arrays written
    # alongside an output are checked for bounds but do not count as outputs.
    culling = "CullPrimitiveEXT" in writes.values()
    started = False
    for line in body.splitlines():
        words = line.split()
        if not words:
            continue
        op, *args = words[2:] if words[0].startswith("%") else words
        if ids and ids.consume(words[0], op, args, definitions):
            continue
        if op in (
            "OpLabel",
            "OpReturn",
            "OpVariable",
            "OpFunctionParameter",
            "OpCompositeConstruct",
            "OpBitcast",
        ):
            continue
        # rust-gpu emits line records for the boolean primitive output.
        if culling and language == "rust" and op in ("OpLine", "OpNoLine"):
            continue
        if op == "OpLoad":
            # DXC loads unused temporary parameters in the entry wrapper.
            target, pointer = definitions[args[1]]
            if target == "OpVariable" and pointer[1] == "Function" and call:
                continue
        if op == "OpSetMeshOutputsEXT":
            if started or [_int(i, definitions) for i in args] != [
                topology.vertices,
                1,
            ]:
                raise IndirectOutput(
                    "Expected fixed mesh output counts for one primitive"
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
            # rust-gpu can store a UVec2 one component at a time. Once that
            # form appears, require both scalar stores, each exactly once.
            if (
                len(indices) == 2
                and writes.get((pointer, (0,))) == "PrimitiveLineIndicesEXT"
            ):
                del writes[pointer, (0,)]
                for lane in (0, 1):
                    writes[pointer, (0, lane)] = "LineIndex"
            if (pointer, indices) not in writes:
                raise IndirectOutput("Indirect, out-of-bounds or partial mesh write")
        elif op == "OpStore" and started:
            dest, value = args[:2]
            chain, access = definitions[dest]
            if chain not in ("OpAccessChain", "OpInBoundsAccessChain"):
                raise IndirectOutput("Expected indexed mesh writes")
            pointer = access[1]
            target, variable = definitions[pointer]
            if target == "OpVariable" and variable[1] == "Private":
                continue
            indices = tuple(_int(i, definitions) for i in access[2:])
            role = writes.pop((pointer, indices), None)
            if not role:
                raise IndirectOutput("Repeated or unexpected mesh write")
            varying = ids and role == "Position" and indices[0] == 1
            _value(
                role, value, definitions, ids.coordinates if varying else (), topology
            )
            if culling:
                _cull_triangle(role, indices[0], value, definitions)
        else:
            raise IndirectOutput("Expected unconditional mesh output stores")
    if ids and ids.converter:
        raise IndirectOutput("Expected one call to the mesh conversion")
    if writes:
        raise IndirectOutput("Missing a complete mesh output write")


def entry(text, name, location, *, language="", visible=False):
    """Check only the validated canonical module about to be submitted."""
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) (%\S+) "([^"]+)"(.*)$', text, re.M)
    if len(entries) != 1 or entries[0][0] != "MeshEXT":
        raise InterfaceChanged("Expected one mesh shader")
    _, entry_id, symbol, slots = entries[0]
    modes = re.findall(r"^\s*OpExecutionMode(?:Id)? %\w+ (.+)$", text, re.M)
    topology = _TOPOLOGIES.get(name, _TRIANGLES)
    size = 3 if name == LOCAL else 1
    expected = [
        f"LocalSize {size} 1 1",
        "OutputPrimitivesEXT 1",
        topology.mode,
        f"OutputVertices {topology.vertices}",
    ]
    if sorted(modes) != sorted(expected):
        raise IndirectOutput(
            "Expected three mesh invocations"
            if name == LOCAL
            else "Expected one mesh invocation emitting the requested primitive"
        )
    per_primitive = set()
    decorations, members, definitions = vertices._annotations(
        text, per_primitive=per_primitive
    )
    # WorkgroupSize takes precedence over LocalSize when both are present.
    for key, tag in list(decorations.items()):
        if tag == ["BuiltIn", "WorkgroupSize"]:
            if [_int(i, definitions) for i in _values(key, definitions)] != [
                size,
                1,
                1,
            ]:
                raise IndirectOutput(
                    "Expected three mesh invocations"
                    if name == LOCAL
                    else "Expected a single mesh invocation"
                )
            del decorations[key]
    required, group = _outputs(
        name,
        location,
        set(slots.split()),
        definitions,
        decorations,
        members,
        per_primitive,
    )
    if name == LOCAL:
        from . import vulkan_mesh_local

        vulkan_mesh_local.check(
            text, entry_id, definitions, required, group, language, visible
        )
    else:
        _writes(text, entry_id, definitions, required, group, language, topology)
    return symbol
