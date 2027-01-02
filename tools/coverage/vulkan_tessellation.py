"""Validate tessellation evaluation shaders for pre-raster position readback."""

import re

from . import vulkan_control
from . import vulkan_geometry as geometry
from . import vulkan_vertices as vertices

QUADS = "tessellation-domain-quads"
ISOLINES = "tessellation-domain-isolines"
POINTS = "tessellation-point-mode"
PATCH_INPUT = "tessellation-patch-input"
EVEN = "tessellation-spacing-fractional-even"
ODD = "tessellation-spacing-fractional-odd"
SPACING = {EVEN: "SpacingFractionalEven", ODD: "SpacingFractionalOdd"}
PROBES = {
    POINTS: "graphics",
    QUADS: "graphics",
    ISOLINES: "graphics",
    "tessellation-evaluation": "stage",
    "tessellation-level-input": "graphics",
    "tessellation-winding-cw": "graphics",
}
# The vector is a separate input on both the GLSL and DXC patch layouts.
EVALUATIONS = {**PROBES, PATCH_INPUT: "graphics", **dict.fromkeys(SPACING, "graphics")}
_LEVELS = {"TessLevelOuter": "4", "TessLevelInner": "2"}
_FLOAT = ("OpTypeFloat", ["32"])


def domain(name):
    return {QUADS: "quads", ISOLINES: "isolines"}.get(name, "triangles")


def _require_corners(text, body, source, count, supplied, definitions):
    # GLSL's unsized array can have 32 elements. Never allow a whole-array
    # load outside the supplied patch or an indirect index into it.
    corners = {str(i) for i in range(supplied)}
    for line in text.partition("= OpFunction ")[2].splitlines():
        tokens = line.split()
        if source not in tokens:
            continue
        if (
            count == str(supplied)
            and len(tokens) >= 5
            and tokens[2] == "OpLoad"
            and tokens[4] == source
        ):
            continue
        if (
            len(tokens) != 6
            or tokens[2] not in ("OpAccessChain", "OpInBoundsAccessChain")
            or tokens[4] != source
            or vertices._output_index(tokens[5], definitions) not in corners
        ):
            raise vertices.IndirectOutput(
                "Could not prove a read from the supplied corners"
            )
    # DXC copies the input positions into a local array before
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

    expected = [domain(name).capitalize()]
    # DXC and slangc rely on the control stage for winding. DXC also
    # leaves spacing there. Neither has a clockwise evaluation probe.
    if language != "hlsl":
        expected.append(SPACING.get(name, "SpacingEqual"))
    if name == POINTS:
        expected.append("PointMode")
    clockwise = name == "tessellation-winding-cw"
    if clockwise or language not in ("hlsl", "slang"):
        expected.append("VertexOrderCw" if clockwise else "VertexOrderCcw")
    modes = re.findall(
        rf"^\s*OpExecutionMode(?:Id)? {re.escape(entry_id)} (.+)$", text, re.M
    )
    # Linked isoline pipelines need an order even though no triangles are
    # generated. The control fixture supplies VertexOrderCcw. A direct
    # SPIR-V or rust-gpu isoline stage can leave it there, never contradict it.
    if (
        name == ISOLINES
        and language in ("spirv", "rust")
        and sorted(modes)
        == [
            "Isolines",
            "SpacingEqual",
        ]
    ):
        return
    if sorted(modes) != sorted(expected):
        raise InterfaceChanged(f"Expected evaluation modes {expected}")


def entry(text, name, language):
    """Check the control points, patch levels and output consumed by the reader."""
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
    patch_input = name == PATCH_INPUT
    if patch_input and language not in ("glsl", "spirv", "hlsl"):
        raise InterfaceChanged("Unsupported evaluation patch profile")
    dxc_patch = patch_input and language == "hlsl"
    position, extra = ("1", "0") if dxc_patch else ("0", "1")
    supplied = {QUADS: 4, ISOLINES: 2}.get(name, 3)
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
        if tag == ["Location", position]:
            kind = "corners"
        elif patch_input and tag == ["Location", extra]:
            kind = "extra"
        elif (
            len(tag) == 2 and tag[0] == "BuiltIn" and tag[1] in ("TessCoord", *_LEVELS)
        ):
            kind = tag[1]
        else:
            raise InterfaceChanged(
                f"Expected a patch at location {position} and evaluation built-ins"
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
        if kind == "extra":
            if not vertices._vec4(target, definitions):
                raise InterfaceChanged(
                    f"Expected a single patch vec4 at location {extra}"
                )
            continue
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
            sizes = (str(supplied),) if dxc_patch else (str(supplied), "32")
            if not vertices._vec4(args[0], definitions) or count not in sizes:
                raise InterfaceChanged(
                    f"Expected {supplied} control points with vec4 positions"
                )
            corners = count
        elif definitions[args[0]] != _FLOAT or count != _LEVELS[kind]:
            raise InterfaceChanged(f"Unexpected {kind} format")

    required = {"TessCoord", "corners"}
    if patch_input:
        required.add("extra")
    # A domain template can carry unused patch levels. DirectX isolines
    # have two outer factors and no inner factors.
    if levels or language in ("hlsl", "slang") or inputs.keys() & _LEVELS.keys():
        required.add("TessLevelOuter")
        if name != ISOLINES:
            required.add("TessLevelInner")
    if not output or seen != interface or set(inputs) != required:
        raise InterfaceChanged("Incomplete evaluation interface")
    patch_slots = {inputs[k] for k in _LEVELS if k in inputs}
    if patch_input:
        patch_slots.add(inputs["extra"])
    if patches != patch_slots:
        raise InterfaceChanged(
            "Expected Patch on exactly the tessellation levels and declared patch inputs"
        )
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
    _require_corners(text, body, inputs["corners"], corners, supplied, definitions)
    return symbol, block


def _alternate_quad(row, clear, patch):
    """Two triangles must share one diagonal and retain their individual winding."""
    import numpy as np

    # Each pixel is addressed by its missing corner. Either diagonal and
    # cyclic permutations of the three corners keep the patch's winding.
    faces = ((1, 2, 3), (0, 2, 3), (0, 3, 1), (0, 2, 1))
    covered = []
    for slot, pixel in enumerate(row):
        if np.array_equal(pixel, clear):
            continue
        corners = faces[slot]
        if not any(
            np.array_equal(
                pixel,
                np.asarray((*corners[i:], *corners[:i], patch), dtype="<f4").view(
                    "<u4"
                ),
            )
            for i in range(3)
        ):
            return False
        covered.append(slot)
    return covered in ([0, 3], [1, 2])


def alternate(name, words, expected):
    """A different legal tessellation order cannot establish a measured result."""
    import numpy as np

    # Point slots are determined by position rather than submission order.
    if name in (POINTS, vulkan_control.POINTS):
        return False
    if name in SPACING or name == vulkan_control.EVEN:
        # Each pixel records one triangle. Only a cyclic permutation
        # preserves winding, with the patch ID and guards unchanged.
        clear = expected[-4:]
        for pixel, wanted in zip(words.reshape(-1, 4), expected.reshape(-1, 4)):
            if np.array_equal(pixel, wanted):
                continue
            if np.array_equal(wanted, clear) or not (
                np.array_equal(pixel, wanted[[1, 2, 0, 3]])
                or np.array_equal(pixel, wanted[[2, 0, 1, 3]])
            ):
                return False
        return True
    if name == QUADS:
        clear = expected.reshape(4, 4, 4)[0, 1]
        return all(
            _alternate_quad(row, clear, patch)
            for patch, row in enumerate(words.reshape(4, 4, 4))
        )
    if name == ISOLINES:
        for row, wanted in zip(words.reshape(4, 4, 4), expected.reshape(4, 4, 4)):
            # Single-line patches have a third clear pixel. Never accept
            # swapping two words of a guard as another legal orientation.
            n = 1 if np.array_equal(wanted[1], wanted[2]) else 2
            if not np.array_equal(row[n:], wanted[n:]):
                return False
            for pixel, line in zip(row[:n], wanted[:n]):
                if not (
                    np.array_equal(pixel, line)
                    or np.array_equal(pixel, line[[1, 0, 2, 3]])
                ):
                    return False
        return True

    for pixels, wanted in zip(words.reshape(4, 4, 4), expected.reshape(4, 4, 4)):
        if not np.array_equal(pixels[3], wanted[3]) or not any(
            np.array_equal(pixels[:3], np.roll(wanted[:3], step, axis=0))
            for step in range(3)
        ):
            return False
    return True


def patch_domain(source, *, intermediate=False, domain_only=False):
    """Check a full hull/domain file or an explicitly selected domain projection."""
    if ("#" in source and not intermediate) or "\\" in source:
        return False
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    compact = "".join(code.lower().split())
    # slangc retains just the selected domain and spells its width int(3).
    # Check that intermediate as well as the complete input before DXC.
    if compact.count("outputpatch") != 1:
        return False
    if intermediate:
        return (
            compact.count('[domain("tri")]') == 1
            and "inputpatch" not in compact
            and re.search(r"outputpatch<\w+,(?:3|int\(3\))>", compact) is not None
        )
    if domain_only:
        return (
            compact.count('[domain("tri")]') == 1
            and compact.count('[shader("domain")]') == 1
            and "inputpatch" not in compact
            and "outputcontrolpoints" not in compact
            and "patchconstantfunc" not in compact
            and re.search(r"outputpatch<\w+,3>", compact) is not None
            and control_modes(code, PATCH_INPUT)
        )
    # Generated HLSL also emits a forward declaration. Discount it only
    # when it is repeated verbatim on the definition.
    prototype = re.search(
        r"\b(\w+\s+\w+\s*\(\s*InputPatch<\w+,\s*3>\s+\w+\s*\))\s*;", code
    )
    if (
        prototype
        and prototype[1] + " {" in code
        and compact.count('[shader("hull")]') == 1
    ):
        compact = compact.replace("".join(prototype[0].lower().split()), "", 1)
    return (
        compact.count('[domain("tri")]') == 2
        and compact.count("inputpatch") == 2
        and len(re.findall(r"inputpatch<\w+,3>", compact)) == 2
        and compact.count("[outputcontrolpoints(3)]") == 1
        and compact.count('[partitioning("integer")]') == 1
        and control_modes(code, PATCH_INPUT)
        and re.findall(r"\bOutputPatch\s*<\s*\w+\s*,\s*(\w+)\s*>", code) == ["3"]
    )


def control_modes(code, name):
    """If a domain source also specifies hull attributes the fixture must agree."""
    attributes = re.findall(
        r'\[\s*(partitioning|outputtopology)\s*\(\s*"([^"]+)"\s*\)\s*\]',
        code.lower(),
    )
    declared = re.findall(r"\[\s*(?:partitioning|outputtopology)\b", code.lower())
    topology = "line" if name == ISOLINES else "triangle_ccw"
    return len(attributes) == len(declared) and sorted(attributes) in (
        [],
        [("outputtopology", topology), ("partitioning", "integer")],
    )
