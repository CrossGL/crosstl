"""Preflight two point streams before capturing either one on Vulkan."""

import re

from tests.conformance.interface import InterfaceChanged

from . import vulkan_geometry as geometry
from . import vulkan_vertices as vertices


def _annotations(text):
    # Location or BuiltIn and Stream can decorate the same output. Keep
    # rejecting all other duplicate and indirect vertex decorations.
    streams = {}
    rest = []
    for line in text.splitlines():
        words = line.split()
        if len(words) == 4 and words[0] == "OpDecorate" and words[2] == "Stream":
            if words[1] in streams:
                raise InterfaceChanged("Duplicate output stream decoration")
            streams[words[1]] = words[3]
        else:
            rest.append(line)
    return streams, *vertices._annotations("\n".join(rest))


def _boundaries(text, definitions, source, position, block, extra):
    """Every emit consumes fresh values. Neither a cut nor order is visible in point feedback."""
    from .vulkan_mesh_conversion import instructions

    bodies = re.findall(r"= OpFunction [^\n]*\n(.*?)OpFunctionEnd", text, re.S)
    if len(bodies) != 1:
        raise vertices.IndirectOutput("Expected one straight-line geometry function")
    code = instructions(bodies[0])
    if len(code) < 2 or code[0][1] != "OpLabel" or code[-1][1] != "OpReturn":
        raise vertices.IndirectOutput("Expected one geometry basic block")
    inputs = set()
    positions = set() if block else {position}
    defined = set()
    for key, (op, args) in definitions.items():
        if op in ("OpConstant", "OpConstantNull") or (
            op == "OpConstantComposite" and all(value in defined for value in args[1:])
        ):
            defined.add(key)
    sequence = []
    for key, op, args in code[1:-1]:
        if op in ("OpLine", "OpNoLine"):
            continue
        if op in ("OpAccessChain", "OpInBoundsAccessChain"):
            if len(args) == 3 and vertices._output_index(args[2], definitions) == "0":
                if args[1] == source:
                    inputs.add(key)
                    continue
                if block and args[1] == position:
                    positions.add(key)
                    continue
        elif op == "OpLoad":
            if args[1] in inputs:
                defined.add(key)
                continue
        elif op in ("OpFMul", "OpVectorTimesScalar", "OpCompositeConstruct"):
            if all(value in defined for value in args[1:]):
                defined.add(key)
                continue
        elif op == "OpStore":
            if args[1] in defined and (args[0] in positions or args[0] == extra):
                sequence.append((op, "1" if args[0] == extra else "0"))
                continue
        elif op in ("OpEmitStreamVertex", "OpEndStreamPrimitive"):
            kind, words = definitions[args[0]]
            if kind == "OpConstant" and definitions[words[0]] in vertices._INT:
                sequence.append((op, words[1]))
                continue
        raise vertices.IndirectOutput(f"Unverified geometry stream instruction {op}")
    if sequence != [
        (op, index)
        for index in ("0", "1")
        for op in ("OpStore", "OpEmitStreamVertex", "OpEndStreamPrimitive")
    ]:
        raise InterfaceChanged(
            "Expected a write, emission and cut on stream zero then one"
        )


def outputs(text, slots, language):
    streams, decorations, members, definitions = _annotations(text)
    active = set(slots.split())
    variables = {}
    for key, storage, target in geometry.interface_pointers(
        text, definitions, decorations, active, language
    ):
        role = "input" if storage == "Input" else streams.pop(key, "")
        if key not in active or role in variables:
            raise InterfaceChanged("Unexpected geometry stream interface")
        variables[role] = key, target
    if set(variables) != {"input", "0", "1"} or len(active) != 3:
        raise InterfaceChanged("Expected a single input and two stream outputs")
    # The importer can retain an inactive PointSize output from gl_PerVertex.
    # interface_pointers has already verified its type and absence from code.
    for key, index in streams.items():
        op, args = definitions[key]
        if index != "0" or op != "OpVariable" or args[1] != "Output" or key in active:
            raise InterfaceChanged("Unexpected geometry stream decoration")
    source, array = variables["input"]
    geometry.require_input(source, array, 1, decorations, definitions)
    position, target = variables["0"]
    block = geometry.position_block(position, target, definitions, decorations, members)
    extra, vector = variables["1"]
    if (
        decorations.pop(extra, []) != ["Location", "0"]
        or not vertices._vec4(vector, definitions)
        or decorations
        or members
    ):
        raise InterfaceChanged("Expected a vec4 at location zero on stream one")
    _boundaries(text, definitions, source, position, block, extra)
    return position, target if block else "", extra
