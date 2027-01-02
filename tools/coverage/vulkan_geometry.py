"""Validate the input and output topology of a Vulkan geometry probe."""

import re

from . import vulkan_emissions as emissions
from . import vulkan_vertices as vertices

INSTANCED = "geometry-invocations"
STREAMS = "geometry-streams"
STRIPS = {
    "geometry-output-line-strip": ("OutputLineStrip", 2),
    "geometry-output-triangle-strip": ("OutputTriangleStrip", 3),
}


SINGLE_STREAM = {
    **dict.fromkeys(STRIPS, "points"),
    INSTANCED: "invocations",
    "geometry": "points",
    "geometry-input-lines": "lines",
    "geometry-input-triangles": "triangles",
    "geometry-input-lines-adjacency": "lines-adjacency",
    "geometry-input-triangles-adjacency": "triangles-adjacency",
}

TOPOLOGIES = {
    **SINGLE_STREAM,
    STREAMS: "points",
    **dict.fromkeys(emissions.FEATURES, "points"),
}
QUADRANTS = STRIPS.keys() | emissions.FEATURES.keys()
FEEDBACK = QUADRANTS | {STREAMS}

_MODES = {
    "invocations": ("InputPoints", 1),
    "points": ("InputPoints", 1),
    "lines": ("InputLines", 2),
    "triangles": ("Triangles", 3),
    "lines-adjacency": ("InputLinesAdjacency", 4),
    "triangles-adjacency": ("InputTrianglesAdjacency", 6),
}


def _check_scale(body, definitions, invocation, params, helper, converter):
    """Only a pure conversion of InvocationId + 1 can branch inside the DXC wrapper."""
    from . import vulkan_mesh_conversion as conversion

    # Trace the uint through the entry's argument copies. DXC can cast it
    # through a signed 32-bit local when the source is Rust. Inputs 1 and
    # 2 are the only arguments we check through the conversion's branches.
    ids = {invocation}
    scales = set()
    for key, op, args in conversion.instructions(body):
        if op == "OpFunctionParameter" and params.get(key) in ids:
            ids.add(key)
        elif op == "OpLoad" and args[1] in ids:
            ids.add(key)
        elif (
            op == "OpBitcast"
            and args[1] in ids
            and definitions[args[0]] in vertices._INT
        ):
            ids.add(key)
        elif (
            op == "OpIAdd"
            and args[1] in ids
            and definitions[args[2]] == ("OpConstant", [args[0], "1"])
        ):
            scales.add(key)
        elif op == "OpStore":
            pointer, value = args[:2]
            kind, words = definitions[pointer]
            if (
                kind not in ("OpVariable", "OpAccessChain", "OpInBoundsAccessChain")
                or pointer in ids
                or pointer in scales
            ):
                raise vertices.IndirectOutput("Aliased geometry conversion input")
            if value in ids or value in scales:
                if kind != "OpVariable" or words[1:] != ["Function"]:
                    raise vertices.IndirectOutput(
                        "Expected a local geometry invocation copy"
                    )
                (ids if value in ids else scales).add(pointer)
        elif op == "OpFunctionCall":
            if (
                len(args) != 3
                or args[1] != helper
                or args[2] not in scales
                or definitions[args[0]] != ("OpTypeFloat", ["32"])
            ):
                raise vertices.IndirectOutput("Unknown geometry invocation conversion")
    conversion.check(converter, definitions, inputs=(1, 2))


def require_position(
    text, definitions, entry_id, output, block, *, emit, invocation=None
):
    """Require a fresh position before every emitted vertex, or one for an evaluation shader."""
    from tests.conformance.interface import InterfaceChanged

    # A single unconditional call is how DXC forwards the entry's input
    # to the function containing the stream append. Never draw through an
    # unproven branch or an indirect update of the per-vertex block.
    bodies = dict(
        re.findall(
            r"^\s*(%\w+) = OpFunction [^\n]*\n(.*?)OpFunctionEnd", text, re.M | re.S
        )
    )
    body = bodies[entry_id]
    calls = list(re.finditer(r"^.*= OpFunctionCall %\w+ (%\w+)(.*)$", body, re.M))
    if len(calls) == 1:
        call = calls[0]
        body = body[: call.start()] + bodies[call[1]] + body[call.end() :]
    if "OpFunctionCall" in body:
        if (
            not invocation
            or len(calls) != 1
            or len(bodies) != 3
            or calls[0][1] == entry_id
            or body.count("OpFunctionCall") != 1
        ):
            raise vertices.IndirectOutput("Unproven geometry call")
        wrapper = calls[0][1]
        (helper,) = bodies.keys() - {entry_id, wrapper}
        params = re.findall(r"^\s*(%\w+) = OpFunctionParameter ", bodies[wrapper], re.M)
        arguments = dict(zip(params, calls[0][2].split()))
        _check_scale(body, definitions, invocation, arguments, helper, bodies[helper])
    if re.search(
        r"\bOp(?:Branch\w*|Switch|CopyMemory\w*|EmitStreamVertex|EndStreamPrimitive|Unreachable)\b",
        body,
    ):
        raise vertices.IndirectOutput("Could not prove a straight-line position write")

    written = False
    emitted = 0
    ended = False
    for line in body.splitlines():
        op, *args = line.split() or [""]
        if emit > 1 and op == "OpEndPrimitive":
            if ended or emitted != emit:
                raise InterfaceChanged("Expected one complete geometry strip")
            ended = True
        if op == "OpEmitVertex":
            if emitted >= emit or not written:
                raise InterfaceChanged(
                    "Expected a fresh position for each geometry vertex"
                )
            emitted += 1
            written = False
        if op != "OpStore":
            continue
        target, value = args[:2]
        instruction, operands = definitions[target]
        if definitions[operands[0]][1][0] != "Output":
            continue
        if block:
            if (
                instruction not in ("OpAccessChain", "OpInBoundsAccessChain")
                or len(operands) != 3
                or operands[1] != output
                or vertices._output_index(operands[2], definitions) != "0"
            ):
                raise vertices.IndirectOutput(
                    "Expected only a gl_PerVertex position write"
                )
        elif target != output:
            raise vertices.IndirectOutput("Expected a full position write")
        written = definitions[value][0] != "OpUndef"
    if emitted != emit:
        raise InterfaceChanged(f"Expected {emit} complete geometry emissions")
    if not emit and not written:
        raise InterfaceChanged("Expected a written evaluation position")
    return body


def position_block(output, target, definitions, decorations, members):
    """Return the complete gl_PerVertex block length, or zero for a standalone Position."""
    from tests.conformance.interface import InterfaceChanged

    op, fields = definitions[target]
    block = op == "OpTypeStruct"
    if block:
        if decorations.pop(target, []) != ["Block"] or not vertices._per_vertex(
            fields, definitions
        ):
            raise InterfaceChanged("Expected a gl_PerVertex output block")
        for index, builtin in enumerate(vertices._PER_VERTEX[: len(fields)]):
            if members.pop((target, str(index)), []) != ["BuiltIn", builtin]:
                raise InterfaceChanged("Unexpected position block member")
    elif decorations.pop(output, []) != ["BuiltIn", "Position"] or not vertices._vec4(
        target, definitions
    ):
        raise InterfaceChanged("Expected a vec4 position output")
    return len(fields) if block else 0


def interface_pointers(text, definitions, decorations, interface, language):
    """Inspect each stage variable, including declarations outside the active interface."""
    from tests.conformance.interface import InterfaceChanged

    for key, (op, words) in definitions.items():
        if op != "OpVariable" or words[1] in ("Private", "Function"):
            continue
        pointer, storage = words[:2]
        opcode, args = definitions[pointer]
        # The SPIR-V importer can retain the unused PointSize member of
        # gl_PerVertex as a separate declaration. It must be outside the
        # entry interface and absent from every function.
        if (
            language == "spirv"
            and key not in interface
            and storage == "Output"
            and decorations.get(key) == ["BuiltIn", "PointSize"]
            and opcode == "OpTypePointer"
            and args[0] == "Output"
            and definitions[args[1]] == ("OpTypeFloat", ["32"])
            and not re.search(rf"\bOpFunction\b.*{re.escape(key)}\b", text, re.S)
        ):
            del decorations[key]
            continue
        if (
            storage not in ("Input", "Output")
            or opcode != "OpTypePointer"
            or args[0] != storage
        ):
            raise InterfaceChanged("Expected a descriptor-free graphics stage")
        yield key, storage, args[1]


def _check_instanced_access(definitions):
    # Only one point is supplied, even with multiple output vertices or
    # invocations. Using either index as a subscript can read past it.
    for op, args in definitions.values():
        if op in ("OpAccessChain", "OpInBoundsAccessChain"):
            # DXC may wrap the input vector in a one-field record.
            if len(args) in (3, 4) and all(
                vertices._output_index(index, definitions) == "0" for index in args[2:]
            ):
                continue
            raise vertices.IndirectOutput("Expected only the first geometry input")
        if op in (
            "OpPtrAccessChain",
            "OpInBoundsPtrAccessChain",
            "OpVectorExtractDynamic",
            "OpVectorInsertDynamic",
        ):
            raise vertices.IndirectOutput("Indirect geometry input")


def require_input(source, array, count, decorations, definitions):
    from tests.conformance.interface import InterfaceChanged

    op, fields = definitions[array]
    if (
        decorations.pop(source, []) != ["Location", "0"]
        or op != "OpTypeArray"
        or not vertices._vec4(fields[0], definitions)
        or definitions[fields[1]][0] != "OpConstant"
        or definitions[fields[1]][1][1:] != [str(count)]
    ):
        raise InterfaceChanged(
            f"Expected a geometry input vec4[{count}] at location zero"
        )


def entry(text: str, name: str, language: str) -> str:
    symbol, _ = interface(text, name, language)
    return symbol


def interface(text: str, name: str, language: str):
    """Check a validated geometry module before using the fixed input and output fixtures."""
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) (%\S+) "([^"]+)"(.*)$', text, re.M)
    if len(entries) != 1 or entries[0][0] != "Geometry":
        raise InterfaceChanged("Expected one geometry shader")
    _, entry_id, symbol, slots = entries[0]
    mode, count = _MODES[TOPOLOGIES[name]]
    invocations = 2 if name == INSTANCED else 1
    output_mode, vertices_out = STRIPS.get(
        name, ("OutputPoints", 2 if name == STREAMS else 1)
    )
    if name in emissions.FEATURES:
        output_mode, vertices_out = (
            ("OutputLineStrip", 4) if name in emissions.LINES else ("OutputPoints", 2)
        )
    required = [
        mode,
        output_mode,
        f"OutputVertices {vertices_out}",
        f"Invocations {invocations}",
    ]
    modes = re.findall(r"^\s*OpExecutionMode(?:Id)? %\w+ (.+)$", text, re.M)
    if sorted(modes) != sorted(required):
        raise InterfaceChanged(f"Expected geometry modes {required}")
    if name == STREAMS:
        from . import vulkan_geometry_streams

        return symbol, (
            entry_id,
            *vulkan_geometry_streams.outputs(text, slots, language),
        )
    if name in emissions.STREAMS:
        from . import vulkan_geometry_streams

        streams, decorations, members, definitions = (
            vulkan_geometry_streams.annotations(text)
        )
    else:
        decorations, members, definitions = vertices._annotations(text)
    interface = set(slots.split())
    expected = {"Input", "Output"}
    if name == INSTANCED:
        expected.add("InvocationId")
    if name == INSTANCED or name in QUADRANTS:
        _check_instanced_access(definitions)
    variables = {}
    for key, storage, target in interface_pointers(
        text, definitions, decorations, interface, language
    ):
        if storage == "Input" and decorations.get(key) == ["BuiltIn", "InvocationId"]:
            if definitions[target] not in vertices._INT:
                raise InterfaceChanged("Expected a 32-bit geometry invocation ID")
            del decorations[key]
            storage = "InvocationId"
        if key not in interface or storage in variables:
            raise InterfaceChanged(
                "Expected descriptor-free geometry inputs and outputs"
            )
        variables[storage] = (key, target)
    if set(variables) != expected or len(interface) != len(expected):
        raise InterfaceChanged(
            "Expected the declared geometry inputs and one position output"
        )
    source, array = variables["Input"]
    require_input(source, array, count, decorations, definitions)
    # rust-gpu retains the tightly packed stride on its private copy of the array.
    if language == "rust":
        for key, tag in list(decorations.items()):
            if (
                key != array
                and tag == ["ArrayStride", "16"]
                and definitions[key] == definitions[array]
            ):
                del decorations[key]
    output, target = variables["Output"]
    block = position_block(output, target, definitions, decorations, members)
    if members or decorations:
        raise InterfaceChanged("Unexpected geometry decoration")
    if name in emissions.FEATURES:
        from . import vulkan_geometry_streams

        if name in emissions.STREAMS:
            if streams.pop(output, "") != "0":
                raise InterfaceChanged("Expected a position on stream zero")
            vulkan_geometry_streams.inactive_outputs(streams, definitions, interface)
        vulkan_geometry_streams.emission(text, definitions, source, output, block, name)
        return symbol, (entry_id, output, target if block else "")
    invocation = (
        variables["InvocationId"][0]
        if name == INSTANCED and language == "hlsl"
        else None
    )
    require_position(
        text,
        definitions,
        entry_id,
        output,
        block,
        emit=vertices_out,
        invocation=invocation,
    )
    return symbol, (entry_id, output, target if block else "")
