"""Validate triangle tessellation evaluation shaders for pre-raster position readback."""

import re

from . import vulkan_geometry as geometry
from . import vulkan_vertices as vertices

PROBES = {
    "tessellation-evaluation": "stage",
    "tessellation-level-input": "graphics",
    "tessellation-winding-cw": "graphics",
}
_LEVELS = {"TessLevelOuter": "4", "TessLevelInner": "2"}
_FLOAT = ("OpTypeFloat", ["32"])


def _require_corners(text, body, source, count, definitions):
    # GLSL's unsized array can have 32 elements, of which only three are
    # supplied. Never submit a whole-array load or an indirect index into it.
    for line in text.partition("= OpFunction ")[2].splitlines():
        tokens = line.split()
        if source not in tokens:
            continue
        if (
            count == "3"
            and len(tokens) >= 5
            and tokens[2] == "OpLoad"
            and tokens[4] == source
        ):
            continue
        if (
            len(tokens) != 6
            or tokens[2] not in ("OpAccessChain", "OpInBoundsAccessChain")
            or tokens[4] != source
            or vertices._output_index(tokens[5], definitions) not in {"0", "1", "2"}
        ):
            raise vertices.IndirectOutput(
                "Could not prove a read from the three supplied corners"
            )
    # DXC copies its three input positions into a local array before
    # indexing it in the function called by the entry point.
    for base, indices in re.findall(
        r"= Op(?:InBounds)?AccessChain %\w+ (%\w+) (.*)$", body, re.M
    ):
        pointer = definitions[base][1][0]
        target = definitions[pointer][1][1]
        for key in indices.split():
            index = int(vertices._output_index(key, definitions))
            op, args = definitions[target]
            if op == "OpTypeStruct" and 0 <= index < len(args):
                target = args[index]
                continue
            if op == "OpTypeArray":
                bound = int(vertices._output_index(args[1], definitions))
            elif op == "OpTypeVector":
                bound = int(args[1])
            else:
                raise vertices.IndirectOutput("Unsupported evaluation access chain")
            if not 0 <= index < bound:
                raise vertices.IndirectOutput("Out-of-range evaluation access")
            target = args[0]


def _modes(text, name, language, entry_id):
    from tests.conformance.interface import InterfaceChanged

    expected = ["Triangles"]
    # DXC and slangc rely on the control stage for winding. DXC also
    # leaves spacing there. Neither has a clockwise evaluation probe.
    if language != "hlsl":
        expected.append("SpacingEqual")
    clockwise = name == "tessellation-winding-cw"
    if clockwise or language not in ("hlsl", "slang"):
        expected.append("VertexOrderCw" if clockwise else "VertexOrderCcw")
    modes = re.findall(
        rf"^\s*OpExecutionMode(?:Id)? {re.escape(entry_id)} (.+)$", text, re.M
    )
    if sorted(modes) != sorted(expected):
        raise InterfaceChanged(f"Expected evaluation modes {expected}")


def entry(text, name, language):
    """Check the three control points, patch levels and output consumed by the reader."""
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) (%\S+) "([^"]+)"(.*)$', text, re.M)
    evaluation = [e for e in entries if e[0] == "TessellationEvaluation"]
    if len(evaluation) != 1:
        raise InterfaceChanged("Expected one tessellation evaluation shader")
    _, entry_id, symbol, slots = evaluation[0]
    _modes(text, name, language, entry_id)
    control = set()
    if len(entries) > 1:
        # Some translations retain the input's hull stage in the same module.
        # Only the evaluation entry runs. Its interface must be disjoint from
        # the other entry's, which the SPIR-V validator checks independently.
        hull = [e for e in entries if e[0] == "TessellationControl"]
        if len(entries) != 2 or not hull or language not in ("rust", "spirv"):
            raise vertices.IndirectOutput(
                "Unexpected second entry in the evaluation module"
            )
        control = set(hull[0][3].split())
        if not control or control.intersection(slots.split()):
            raise vertices.IndirectOutput(
                "Expected separate patch control and evaluation interfaces"
            )
    patches = set()
    decorations, members, definitions = vertices._annotations(text, patches=patches)
    interface = set(slots.split())
    output = None
    corners = None
    inputs = {}
    levels = name == "tessellation-level-input"
    seen = set()
    for key, storage, target in geometry.interface_pointers(
        text, definitions, decorations, interface, language
    ):
        if key in control:
            decorations.pop(key, None)
            patches.discard(key)
            continue
        if key in interface:
            seen.add(key)
        if storage == "Output":
            if output or key not in interface:
                raise InterfaceChanged("Expected a single position output")
            output = (key, target)
            continue
        tag = decorations.pop(key, [])
        if tag == ["Location", "0"]:
            kind = "corners"
        elif (
            len(tag) == 2 and tag[0] == "BuiltIn" and tag[1] in ("TessCoord", *_LEVELS)
        ):
            kind = tag[1]
        else:
            raise InterfaceChanged(
                "Expected a location-zero patch and evaluation built-ins"
            )
        if kind in inputs:
            raise InterfaceChanged(f"Duplicate evaluation input {kind}")
        inputs[kind] = key
        # Slang retains the two unused patch declarations on the domain
        # entry that reads only barycentrics. They must really be unused.
        if key not in interface and not (
            language == "slang"
            and kind in _LEVELS
            and not levels
            and not re.search(rf"\bOpFunction\b.*{re.escape(key)}\b", text, re.S)
        ):
            raise InterfaceChanged(f"Missing evaluation input {kind}")
        op, args = definitions[target]
        if kind == "TessCoord":
            if (
                op != "OpTypeVector"
                or args[1:] != ["3"]
                or definitions[args[0]] != _FLOAT
            ):
                raise InterfaceChanged("Expected vec3 tessellation coordinates")
            continue
        if op != "OpTypeArray" or definitions[args[1]][0] != "OpConstant":
            raise InterfaceChanged("Expected a fixed-size evaluation input")
        count = definitions[args[1]][1][1]
        if kind == "corners":
            if not vertices._vec4(args[0], definitions) or count not in ("3", "32"):
                raise InterfaceChanged(
                    "Expected three control points with vec4 positions"
                )
            corners = count
        elif definitions[args[0]] != _FLOAT or count != _LEVELS[kind]:
            raise InterfaceChanged(f"Unexpected {kind} format")

    required = {"TessCoord", "corners"}
    # The CrossGL domain template carries both level declarations even
    # in a pure barycentric probe. Only the level probe requires their use.
    if levels or language in ("hlsl", "slang") or inputs.keys() & _LEVELS.keys():
        required.update(_LEVELS)
    if not output or seen != interface or set(inputs) != required:
        raise InterfaceChanged("Incomplete evaluation interface")
    if patches != {inputs[k] for k in _LEVELS if k in inputs}:
        raise InterfaceChanged("Expected Patch on exactly the tessellation levels")
    block = geometry.position_block(*output, definitions, decorations, members)
    if members or decorations:
        raise InterfaceChanged("Unexpected evaluation decoration")
    body = geometry.require_position(
        text, definitions, entry_id, output[0], block, emit=False
    )
    if control.intersection(body.split()):
        raise vertices.IndirectOutput(
            "Unexpected control-stage variable in the evaluation entry"
        )
    _require_corners(text, body, inputs["corners"], corners, definitions)
    return symbol, block


def rotated(words, expected):
    """Other cyclic choices of the first vertex are legal, not bitwise comparisons."""
    import numpy as np

    for pixels, wanted in zip(words.reshape(4, 4, 4), expected.reshape(4, 4, 4)):
        if not np.array_equal(pixels[3], wanted[3]) or not any(
            np.array_equal(pixels[:3], np.roll(wanted[:3], step, axis=0))
            for step in range(3)
        ):
            return False
    return True


def control_modes(code):
    """If a domain source also specifies hull attributes the fixture must agree."""
    attributes = re.findall(
        r'\[\s*(partitioning|outputtopology)\s*\(\s*"([^"]+)"\s*\)\s*\]',
        code.lower(),
    )
    declared = re.findall(r"\[\s*(?:partitioning|outputtopology)\b", code.lower())
    return len(attributes) == len(declared) and sorted(attributes) in (
        [],
        [("outputtopology", "triangle_ccw"), ("partitioning", "integer")],
    )
