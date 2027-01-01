"""Prove the memory footprint of each invocation before running a triangle patch."""

import re

from . import rustgpu
from . import vulkan_geometry as geometry
from . import vulkan_vertices as vertices
from .model import PAIR

VERTICES = "tessellation-patch-vertices"
EXTRA = "tessellation-patch-output"
CCW = "tessellation-control-winding-ccw"
POINTS = "tessellation-control-point-mode"
ODD = "tessellation-control-spacing-fractional-odd"
EVEN = "tessellation-control-spacing-fractional-even"
# The first mode in each pair is the feature's SPIR-V grammar anchor.
MODES = {
    CCW: ("VertexOrderCcw", "SpacingEqual"),
    POINTS: ("PointMode", "SpacingEqual"),
    ODD: ("SpacingFractionalOdd", "VertexOrderCw"),
    EVEN: ("SpacingFractionalEven", "VertexOrderCw"),
}
GLSL_PROBES = {"tessellation-control": "stage", VERTICES: "graphics", EXTRA: "graphics"}
PROBES = {**GLSL_PROBES, **dict.fromkeys(MODES, "graphics")}
_LEVELS = {"TessLevelOuter": 3, "TessLevelInner": 1}


def direct_hull(language, name):
    return (
        language in ("hlsl", "slang")
        and (name == "tessellation-control" or name in MODES)
    ) or (language == "hlsl" and name == EXTRA)


def semantics(code, name, *, domain=False, indexed_export=False):
    """DXC can renumber a changed semantic to the same location."""
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", code, flags=re.S)
    user = re.findall(r"\bFLOAT4\s+\w+\s*:\s*(\w+)", code.upper())
    if indexed_export:
        # The imported Location 0 point arrays become separate control-point structures.
        return name in MODES and user == ["TEXCOORD0", "TEXCOORD0"]
    expected = ["POSITION", "EXTRA"] if name == EXTRA else ["POSITION"]
    # Slang may emit the returned structure before the patch parameters.
    # The reflected module still has to expose a single Position.
    if domain and "SV_POSITION" in user:
        user.remove("SV_POSITION")
    return [s.removesuffix("0") for s in user] == expected


def input_points(row):
    # Both of these native formats declare a full gl_MaxPatchVertices
    # array. A by-value Rust translation can copy it before indexing.
    # Keep the existing three-point fixture on every other route.
    if (
        row.feature.name in rustgpu.CONTROL_PROFILES
        and row.feature.name not in MODES
        and row.feature.language in ("glsl", "spirv")
        and row.into == "rust"
        and row.partner_target == rustgpu.CONTROL_CORE
        and row.direction == PAIR
    ):
        return 32
    return 3


def _shape(target, definitions):
    if definitions[target] in vertices._INT:
        return "integer"
    if vertices._vec4(target, definitions):
        return "vec4"
    op, args = definitions[target]
    if op == "OpTypeArray":
        count = vertices._output_index(args[1], definitions)
        if vertices._vec4(args[0], definitions):
            return "vec4[" + count + "]"
        if definitions[args[0]] == ("OpTypeFloat", ["32"]):
            return "float[" + count + "]"
    return ""


def _interface(text, slots, name, language, supplied, *, origin=""):
    from tests.conformance.interface import InterfaceChanged

    # DXC assigns the patch semantic EXTRA before POSITION.
    position, patch = ("1", "0") if name == EXTRA and language == "hlsl" else ("0", "1")
    inputs = ("vec4[32]",) if supplied == 32 else ("vec4[3]", "vec4[32]")
    if name in MODES:
        # The SPIR-V hull helper declares gl_MaxPatchVertices. Its proof
        # rejects a whole-array load and requires every index in 0..2.
        unsized = language == "spirv" and origin in ("hlsl", "slang", "crossgl")
        inputs = ("vec4[32]",) if unsized else ("vec4[3]",)
    elif language in ("hlsl", "slang"):
        inputs = ("vec4[3]",)
    wanted = {
        ("Input", "BuiltIn", "InvocationId"): ("integer",),
        ("Input", "Location", "0"): inputs,
        ("Output", "Location", position): ("vec4[3]",),
        ("Output", "BuiltIn", "TessLevelOuter"): ("float[4]",),
        ("Output", "BuiltIn", "TessLevelInner"): ("float[2]",),
    }
    shared = set(_LEVELS)
    if name == VERTICES:
        wanted["Input", "BuiltIn", "PatchVertices"] = ("integer",)
    if name == EXTRA:
        wanted["Output", "Location", patch] = ("vec4",)
        shared.add("extra")
    patches = set()
    decorations, members, definitions = vertices._annotations(text, patches=patches)
    ids = {}
    for key, storage, target in geometry.interface_pointers(
        text, definitions, decorations, slots, language
    ):
        decoration = decorations.pop(key, [])
        shapes = wanted.pop((storage, *decoration), ())
        if _shape(target, definitions) not in shapes or len(definitions[key][1]) != 2:
            raise InterfaceChanged("Unexpected control point or patch layout")
        if decoration[0] == "BuiltIn":
            role = decoration[1]
        elif storage == "Input":
            role = "input"
        else:
            role = "position" if decoration[1] == position else "extra"
        ids[role] = key
    if (
        wanted
        or set(ids.values()) != slots
        or decorations
        or members
        or patches != {ids[role] for role in shared}
    ):
        raise InterfaceChanged("Expected three control points and patch-level outputs")
    return ids, definitions


def _blocks(text):
    """Admit one entry without calls or loops. Trace both sides of the owner test."""
    blocks = {}
    block = None
    body = text.partition("= OpFunction ")[2]
    if not body:
        raise vertices.IndirectOutput("Missing control function")
    for line in body.splitlines()[1:]:
        words = line.split()
        if not words:
            continue
        key = None
        if words[0].startswith("%"):
            key, _, *words = words
        op, *args = words
        if op == "OpLabel":
            block = blocks[key] = []
        elif op != "OpFunctionEnd":
            _require(block is not None)
            block.append((key, op, args))
    _require(bool(blocks))
    return blocks


def _require(condition):
    if not condition:
        raise vertices.IndirectOutput(
            "Could not prove bounded, single-owner patch writes"
        )


def _access(args, roles, values, limits):
    _require(len(args) in (3, 4) and args[2] in values)
    base, index = roles.get(args[1]), values[args[2]]
    _require(0 <= index < limits.get(base, 0))
    if len(args) == 4:
        # The optimized Rust control can load the four components separately.
        _require(base == "input" and 0 <= values.get(args[3], -1) < 4)
    return base, index


def _store(args, pointers, remaining, definitions):
    dest = pointers.get(args[0])
    _require(len(args) == 2 and dest in remaining)
    remaining.remove(dest)
    if dest[0] in _LEVELS:
        kind, value = definitions[args[1]]
        # Both values produce one segment, so a changed half-level
        # is safe to draw but must still fail the exact readback.
        _require(kind == "OpConstant" and value[1] in ("1", "0.5"))


def _check_lane(
    lane,
    ids,
    definitions,
    blocks,
    supplied,
    *,
    rust_hull,
    wrapped=False,
    indexed_points=False,
):
    # Only integer indices and control flow are evaluated here. All observed
    # floating-point results still come from the shader's original arithmetic.
    values = {
        key: int(args[1])
        for key, (op, args) in definitions.items()
        if op == "OpConstant" and definitions[args[0]] in vertices._INT
    }
    limits = {"input": supplied, "position": 3, **_LEVELS}
    builtins = {ids["InvocationId"]: lane}
    if "PatchVertices" in ids:
        builtins[ids["PatchVertices"]] = supplied
    roles = {key: role for role, key in ids.items()}
    remaining = {("position", lane)}
    if lane == 0:
        remaining.update(
            (role, i) for role, count in _LEVELS.items() for i in range(count)
        )
        if "extra" in ids:
            remaining.add(("extra", None))
    pointers = {}
    if "extra" in ids:
        pointers[ids["extra"]] = ("extra", None)
    uninitialized = {}
    arrays = set()
    # rust-gpu can copy just the three addressed points to a local array.
    # Its bound stays three even on a draw supplying 32 input vertices.
    points = {}
    initialized = 0
    # Only the inlined SPIR-V to Rust wrapper needs these SSA IDs.
    elements, records, copies = {}, {}, set()
    barrier = False
    seen = set()
    before_barrier = []
    label = next(iter(blocks))
    while label not in seen:
        seen.add(label)
        if rust_hull and not barrier:
            before_barrier.append(label)
        for key, op, args in blocks[label]:
            if op == "OpVariable":
                _require(args[1:] == ["Function"])
                uninitialized[key] = args[0]
            elif op in ("OpAccessChain", "OpInBoundsAccessChain"):
                if indexed_points and args[1] in uninitialized:
                    op_type, pointer = definitions[uninitialized.pop(args[1])]
                    _require(
                        "local" not in limits
                        and op_type == "OpTypePointer"
                        and len(pointer) == 2
                        and pointer[0] == "Function"
                        and _shape(pointer[1], definitions) == "vec4[3]"
                    )
                    limits["local"] = 3
                    roles[args[1]] = "local"
                if wrapped and roles.get(args[1]) == "records":
                    # Access one component of points[i].position.
                    _require(len(args) == 5 and values.get(args[3]) == 0)
                    _require(
                        0 <= values.get(args[2], -1) < 3
                        and 0 <= values.get(args[4], -1) < 4
                    )
                    pointers[key] = ("input", values[args[2]])
                else:
                    pointers[key] = _access(args, roles, values, limits)
            elif op == "OpLoad":
                _require(len(args) == 2)
                if args[1] in builtins:
                    values[key] = builtins[args[1]]
                elif args[1] == ids["input"]:
                    # A whole-array copy must fit the chosen input patch exactly.
                    _require(_shape(args[0], definitions) == f"vec4[{supplied}]")
                    arrays.add(key)
                else:
                    role, slot = pointers.get(args[1], (None, None))
                    if role == "local":
                        _require(initialized == 3 and slot == lane)
                    else:
                        _require(role == "input")
                        if indexed_points and vertices._vec4(args[0], definitions):
                            points[key] = slot
            elif wrapped and op == "OpCompositeExtract":
                # rust-gpu inlines the wrapper that copies three vec4s
                # into an array of three single-field control points.
                _require(
                    len(args) == 3 and args[1] in arrays and args[2] in ("0", "1", "2")
                )
                elements[key] = int(args[2])
            elif (
                wrapped
                and op == "OpCompositeConstruct"
                and not vertices._vec4(args[0], definitions)
            ):
                kind, members = definitions[args[0]]
                if kind == "OpTypeStruct":
                    _require(
                        len(members) == 1 and vertices._vec4(members[0], definitions)
                    )
                    _require(len(args) == 2 and args[1] in elements)
                    records[key] = elements[args[1]]
                else:
                    _require(
                        kind == "OpTypeArray"
                        and vertices._output_index(members[1], definitions) == "3"
                    )
                    _require(
                        len(args) == 4
                        and {records.get(k) for k in args[1:]} == {0, 1, 2}
                    )
                    copies.add(key)
            elif op == "OpStore" and args[0] in uninitialized:
                # Track only a single assignment of the input array or an
                # integer built-in to each function-local temporary.
                _require(len(args) == 2)
                del uninitialized[args[0]]
                if wrapped and args[1] in copies:
                    roles[args[0]] = "records"
                elif args[1] in arrays:
                    roles[args[0]] = "input"
                else:
                    _require(args[1] in values)
                    builtins[args[0]] = values[args[1]]
            elif op == "OpStore" and pointers.get(args[0], (None,))[0] == "local":
                # Require exactly one ordered copy of input[i] to local[i].
                _require(
                    len(args) == 2
                    and pointers[args[0]][1] == initialized
                    and points.get(args[1]) == initialized
                )
                initialized += 1
            elif op == "OpStore":
                if rust_hull:
                    position = pointers.get(args[0]) == ("position", lane)
                    _require(position != barrier)
                _store(args, pointers, remaining, definitions)
            elif op == "OpControlBarrier":
                # The optimized typed hull reads one full input patch. All
                # three invocations must reach this same barrier after writing
                # their own position and before invocation zero writes levels.
                _require(
                    rust_hull and not barrier and ("position", lane) not in remaining
                )
                _require(
                    len(arrays) == 1 and [values.get(arg) for arg in args] == [2, 4, 0]
                )
                barrier = True
            elif op == "OpBitcast":
                _require(definitions[args[0]] in vertices._INT and args[1] in values)
                _require(0 <= values[args[1]] < 2**31)
                values[key] = values[args[1]]
            elif op in ("OpIEqual", "OpULessThan"):
                _require(args[1] in values and args[2] in values)
                a, b = values[args[1]], values[args[2]]
                if op == "OpULessThan":
                    _require(a >= 0 and b >= 0)
                    values[key] = a < b
                else:
                    values[key] = a == b
            elif op == "OpSwitch":
                # rust-gpu emits a structured scope with only a default label.
                _require(len(args) == 2)
                label = args[1]
            elif op == "OpBranchConditional":
                _require(args[0] in values)
                label = args[1] if values[args[0]] else args[2]
            elif op == "OpBranch":
                label = args[0]
            elif op == "OpReturn":
                _require("local" not in limits or initialized == 3)
                _require(not remaining and barrier == rust_hull)
                return tuple(before_barrier)
            else:
                _require(
                    op in (
                        "OpVectorTimesScalar",
                        "OpCompositeConstruct",
                        "OpFMul",
                        "OpSelectionMerge",
                        "OpConvertSToF",
                        "OpConvertUToF",
                    )
                )
    raise vertices.IndirectOutput("Loop in tessellation control")


def entry(text, name, language, *, supplied=3, hull=False, origin=""):
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) (%\S+) "([^"]+)"(.*)$', text, re.M)
    if len(entries) != 1 or entries[0][0] != "TessellationControl":
        raise InterfaceChanged("Expected one tessellation control shader")
    _, entry_id, symbol, slots = entries[0]
    modes = re.findall(r"^\s*OpExecutionMode(?:Id)? (.*)$", text, re.M)
    expected = [entry_id + " OutputVertices 3"]
    if language in ("hlsl", "slang"):
        _require(direct_hull(language, name))
        hull = True
    proof = language
    wrapped = name in MODES and origin == "spirv-import"
    indexed_export = (
        name in MODES
        and origin in ("rust", "spirv-import")
        and language in ("hlsl", "slang")
    )
    if name in MODES:
        _require(supplied == 3 and language in ("hlsl", "slang", "rust", "spirv"))
        _require(origin in ("hlsl", "slang", "rust", "spirv", "crossgl") or wrapped)
        if (origin == "rust" or wrapped) and not indexed_export:
            _require(language in ("rust", "spirv"))
        expected.extend(entry_id + " " + mode for mode in MODES[name])
        # The original Rust entry and its SPIR-V translation rely on the
        # evaluation stage for Triangles. They write directly, with no
        # patch-constant helper or barrier.
        hull = origin != "rust" or indexed_export
        if hull:
            expected.append(entry_id + " Triangles")
        if origin == "spirv":
            # The published input assembly is a DXC hull with typed
            # arguments to both helpers. Check that complete ABI while
            # retaining the actual SPIR-V assembly as the shader.
            _require(
                language == "spirv" and re.search(r"^\s*OpSource HLSL \d+$", text, re.M)
            )
            proof = "hlsl"
    elif hull:
        _require(
            name in PROBES
            and name != VERTICES
            and supplied == 3
            and language in ("glsl", "spirv", "rust", "hlsl", "slang")
        )
        # The native and CrossGL hull templates request these modes. A GLSL
        # control shader leaves them to the paired evaluation fixture.
        if language != "glsl":
            expected.extend(
                entry_id + " " + mode
                for mode in ("Triangles", "SpacingEqual", "VertexOrderCw")
            )
    if sorted(modes) != sorted(expected):
        raise InterfaceChanged(
            "Expected three control points per triangle and matching hull modes"
        )
    _require("= OpUndef" not in text)
    _require(supplied in (3, 32))
    ids, definitions = _interface(
        text, set(slots.split()), name, language, supplied, origin=origin
    )
    if hull and language != "rust":
        from .vulkan_control_helpers import check

        check(
            text,
            entry_id,
            ids,
            definitions,
            language=proof,
            wrapped=wrapped,
            indexed_inner=indexed_export,
        )
        return symbol
    _require(text.count("= OpFunction ") == 1)
    if hull:
        _require(
            (name == "tessellation-control" or name in MODES)
            and text.count("OpControlBarrier") == 1
        )
    blocks = _blocks(text)
    # Every bounds check before the barrier must take the same path.
    paths = {
        _check_lane(
            lane,
            ids,
            definitions,
            blocks,
            supplied,
            rust_hull=hull,
            wrapped=wrapped,
            indexed_points=language == "rust"
            and not hull
            and name in ("tessellation-control", VERTICES),
        )
        for lane in range(3)
    }
    _require(len(paths) == 1)
    return symbol
