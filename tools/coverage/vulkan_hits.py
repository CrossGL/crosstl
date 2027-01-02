"""Check descriptor-free SPIR-V ray stages and predict procedural hit results."""

import struct

from . import rustgpu
from .model import Feature, Signature, Type

QUERIES = {
    "HitKind": "kind",
    "RayFlags": "flags",
    "DispatchRaysIndex": "launch-index",
    "DispatchRaysDimensions": "launch-size",
    "InstanceID": "custom-index",
    "InstanceIndex": "instance-index",
    "GeometryIndex": "geometry-index",
    "PrimitiveIndex": "primitive-index",
    "RayTMin": "minimum",
    "RayTCurrent": "current",
    "WorldRayOrigin": "origin",
    "WorldRayDirection": "direction",
    "ObjectRayOrigin": "object-origin",
    "ObjectRayDirection": "object-direction",
}
DISTANCES = {"minimum": "RayTminKHR", "current": "RayTmaxKHR"}
OBJECT_VECTORS = {
    "object-origin": "ObjectRayOriginKHR",
    "object-direction": "ObjectRayDirectionKHR",
}
VECTORS = {
    "origin": "WorldRayOriginKHR",
    "direction": "WorldRayDirectionKHR",
    **OBJECT_VECTORS,
}
INDICES = {
    "custom-index": "InstanceCustomIndexKHR",
    "instance-index": "InstanceId",
    "geometry-index": "RayGeometryIndexKHR",
    "primitive-index": "PrimitiveId",
}
_PACKED = {"kind": "HitKindKHR", "flags": "IncomingRayFlagsKHR", **INDICES}
GRIDS = {"launch-index": "LaunchIdKHR", "launch-size": "LaunchSizeKHR"}
_BUILTINS = {**_PACKED, **DISTANCES, **VECTORS, **GRIDS}
_RESULT = {
    **dict.fromkeys(_PACKED, Type("uint")),
    **dict.fromkeys(DISTANCES, Type("float")),
    **dict.fromkeys(VECTORS, Type("float", (3,))),
    **dict.fromkeys(GRIDS, Type("uint", (3,))),
}
QUERY_FEATURES = {
    (language, name): Feature(
        language,
        "function",
        name,
        Signature(_RESULT[stage], ()),
        group=group,
        crossgl=name,
        stage="closest-hit",
    )
    for language, group in (("hlsl", "intrinsics"), ("slang", "hlsl"))
    for name, stage in QUERIES.items()
}

REPORT = "ray-reported-attributes"
ATTRIBUTES = "ray-custom-attributes"
ROUTES = {REPORT: "report", ATTRIBUTES: "attributes"}
TRIANGLES = {"any": "any-hit", "closest": "closest-hit"}
TRIANGLE_MODELS = {"any": "AnyHitKHR", "closest": "ClosestHitKHR"}
TRIANGLE_ROUTES = {name: key for key, name in TRIANGLES.items()}
TRIANGLE_FEATURES = {
    (language, name): Feature(
        language,
        "stage",
        name,
        None,
        group="ExecutionModel." + TRIANGLE_MODELS[key],
        target=rustgpu.RAY_PROFILES[name] if language == "rust" else "",
        stage=name,
    )
    for language in ("glsl", "hlsl", "rust", "slang", "spirv")
    for key, name in TRIANGLES.items()
}
STAGES = {
    "report": "intersection",
    "attributes": "closest-hit",
    **TRIANGLES,
    **dict.fromkeys(_BUILTINS, "closest-hit"),
}
GROUPS = {
    REPORT: "StorageClass.HitAttributeKHR OpReportIntersectionKHR",
    ATTRIBUTES: "StorageClass.HitAttributeKHR OpTypeStruct",
}


def entry(text, stage, *, rust=False):
    """Check the selected entry against the fixed stages and the incoming data."""
    from tests.conformance.interface import InterfaceChanged
    from tests.conformance.vulkan_resources import _definitions

    lines = [
        line.split()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(";")
    ]
    entries = [s for s in lines if s[0] == "OpEntryPoint"]
    model = {
        "report": "IntersectionKHR",
        "attributes": "ClosestHitKHR",
        **TRIANGLE_MODELS,
        **dict.fromkeys(_BUILTINS, "ClosestHitKHR"),
        "plain-miss": "MissKHR",
        "callee": "CallableKHR",
    }[stage]
    if len(entries) != 1 or entries[0][1] != model:
        raise InterfaceChanged(f"Expected a single {model} entry point")
    _, _, function, name, *slots = entries[0]
    caps = {s[1] for s in lines if s[0] == "OpCapability"}
    extensions = {s[1].strip('"') for s in lines if s[0] == "OpExtension"}
    required_caps = {"RayTracingKHR"}
    if rust:
        required_caps.add("VulkanMemoryModel")
    if (
        caps - {"Shader"} != required_caps
        or extensions != {"SPV_KHR_ray_tracing"}
        or ["OpMemoryModel", "Logical", "Vulkan" if rust else "GLSL450"] not in lines
    ):
        raise InterfaceChanged("Unexpected hit shader capabilities or memory model")

    definitions = _definitions(text)
    query = normal_copy = None
    if stage in _BUILTINS:
        query, normal_copy = _query(lines, definitions, stage)
    required = {}
    if stage in STAGES:
        required["HitAttributeKHR"] = "2" if stage in TRIANGLES else "3"
    if stage in ("attributes", "plain-miss") or stage in TRIANGLES or query:
        required["IncomingRayPayloadKHR"] = "4"
    if stage == "callee":
        required["IncomingCallableDataKHR"] = "4"
    for key, (op, args) in definitions.items():
        if op != "OpVariable":
            continue
        pointer, storage, *initial = args
        if storage in ("Private", "Function"):
            continue
        if key == query and key in slots:
            continue
        if initial or key not in slots or storage not in required:
            raise InterfaceChanged("Unexpected hit resource or missing entry interface")
        kind, (space, shape) = definitions[pointer]
        block, fields = definitions[shape]
        # Triangle coordinates can be a bare vec2 in GLSL and SPIR-V.
        # DXC and Slang wrap the same two floats in a one-field struct.
        if block == "OpTypeStruct" and len(fields) == 1:
            field = fields[0]
        elif (
            stage in TRIANGLES
            and storage == "HitAttributeKHR"
            and block == "OpTypeVector"
        ):
            field = shape
        else:
            raise InterfaceChanged(f"Unexpected {storage} layout")
        vector, lanes = definitions[field]
        if (
            kind != "OpTypePointer"
            or space != storage
            or vector != "OpTypeVector"
            or len(lanes) != 2
            or lanes[1] != required.pop(storage)
            or definitions[lanes[0]] != ("OpTypeFloat", ["32"])
        ):
            raise InterfaceChanged(f"Unexpected {storage} layout")
    if required:
        raise InterfaceChanged("Missing hit attributes or incoming payload")
    _body(lines, definitions, function, stage, query, normal_copy)
    return name.strip('"')


_ALLOWED = frozenset("""
OpCapability OpExtension OpMemoryModel OpEntryPoint OpSource OpSourceExtension
OpExtInstImport OpName OpMemberName OpLabel OpReturn OpFunctionEnd
OpCompositeConstruct OpCompositeExtract OpBitcast OpConstant OpConstantNull
OpConstantComposite
""".split())


def _instructions(lines, entry):
    """Check the straight-line DXC wrapper in execution order, including its copy-out."""
    from tests.conformance.interface import InterfaceChanged

    functions = {}
    active = None
    for line in lines:
        result = line[0] if line[0].startswith("%") else ""
        op, *args = line[2:] if result else line
        if op == "OpFunction":
            active = functions[result] = []
        elif active is None:
            yield result, op, args
        else:
            active.append((result, op, args))
    body = functions.pop(entry)
    for result, op, args in body:
        if op != "OpFunctionCall":
            yield result, op, args
            continue
        # DXC emits either a no-argument intersection helper or one helper
        # taking initialized local copies of payload and attributes.
        if len(functions) != 1 or args[1] not in functions:
            raise InterfaceChanged("Unexpected hit shader call")
        helper = functions.pop(args[1])
        parameters = [
            key
            for key, instruction, _ in helper
            if instruction == "OpFunctionParameter"
        ]
        for key, argument in zip(parameters, args[2:], strict=True):
            yield key, "OpFunctionParameter", [argument]
        yield from (item for item in helper if item[1] != "OpFunctionParameter")
    if functions:
        raise InterfaceChanged("Unexpected additional hit function")


def _packed_read(definitions, query, kind, builtin):
    from tests.conformance.interface import InterfaceChanged

    packed = [
        (key, args) for key, (op, args) in definitions.items() if op == "OpBitwiseOr"
    ]
    if len(packed) != 1:
        raise InterfaceChanged(f"Expected one packed {builtin}")
    bits, (target, read, mask) = packed[0]
    if target != kind or definitions[read] != ("OpLoad", [kind, query]):
        raise InterfaceChanged(f"Expected a packed {builtin} read")
    return bits, mask


def _packed_uint(definitions, query, uint, builtin):
    from tests.conformance.interface import InterfaceChanged

    if definitions[uint] != ("OpTypeInt", ["32", "0"]):
        raise InterfaceChanged(f"Expected an unsigned 32-bit {builtin}")
    # All fixture queries fit in the low seven bits of a normal binary32
    # word. Check those bits against the two runtime results.
    bits, mask = _packed_read(definitions, query, uint, builtin)
    op, (scalar, base) = definitions[mask]
    if op != "OpConstant" or scalar != uint or (int(base) & ~127) != 0x3F800000:
        raise InterfaceChanged(f"Expected a packed {builtin} read")

    return bits


def _packed_grid(definitions, query, kind, builtin):
    """Require three unsigned lanes packed with the same normal float mask."""
    from tests.conformance.interface import InterfaceChanged

    op, fields = definitions[kind]
    if (
        op != "OpTypeVector"
        or fields[1:] != ["3"]
        or definitions[fields[0]] != ("OpTypeInt", ["32", "0"])
    ):
        raise InterfaceChanged(f"Expected an unsigned 32-bit triplet for {builtin}")
    bits, mask = _packed_read(definitions, query, kind, builtin)
    # DXC declares a constant triplet. Slang constructs the same triplet in the entry.
    op, (target, *lanes) = definitions[mask]
    if (
        op not in ("OpConstantComposite", "OpCompositeConstruct")
        or target != kind
        or len(lanes) != 3
        or len(set(lanes)) != 1
        or definitions[lanes[0]] != ("OpConstant", [fields[0], str(0x3F800000)])
    ):
        raise InterfaceChanged(f"Expected a mask for all three {builtin} lanes")
    casts = [args for op, args in definitions.values() if op == "OpBitcast"]
    if len(casts) != 1 or casts[0][1:] != [bits]:
        raise InterfaceChanged(f"Expected a bitcast of the packed {builtin} lanes")
    return "OpBitcast", casts[0]


def _normal_copy(definitions, kind, pointer, value):
    """DXC saves the normal in a local float3 before reading its x component."""
    from tests.conformance.interface import InterfaceChanged

    storage, args = definitions[pointer]
    extract, fields = definitions[value]
    if (
        storage == "OpVariable"
        and args[1:] == ["Function"]
        and definitions[args[0]] == ("OpTypePointer", ["Function", kind])
        and extract == "OpCompositeExtract"
        and fields[0] == kind
        and fields[2:] == ["0"]
    ):
        load, source = definitions[fields[1]]
        if (
            load == "OpLoad"
            and definitions[source[1]][0] == "OpVariable"
            and definitions[source[1]][1][1:] == ["HitAttributeKHR"]
        ):
            return pointer
    raise InterfaceChanged("Expected a local copy of the hit normal")


def _vector_returned(definitions, read, values):
    """Slang inserts the vector whole. DXC extracts each of its three lanes."""
    lanes = set()
    for value in values:
        op, args = definitions[value]
        if (op, args) == read:
            return True
        if op == "OpCompositeExtract" and definitions[args[1]] == read:
            lanes.update(args[2:])
    return lanes == {"0", "1", "2"}


def _query(lines, definitions, stage):
    """Require one matching built-in and carry its value to the payload."""
    from tests.conformance.interface import InterfaceChanged

    builtin = _BUILTINS[stage]
    decorations = [line[1:] for line in lines if line[0] == "OpDecorate"]
    if len(decorations) != 1 or decorations[0][1:] != ["BuiltIn", builtin]:
        raise InterfaceChanged(f"Expected a single {builtin} input")
    query = decorations[0][0]
    op, binding = definitions[query]
    if op != "OpVariable" or len(binding) != 2 or binding[1] != "Input":
        raise InterfaceChanged(f"Expected one {builtin} input without an initializer")
    ptr, (space, kind) = definitions[binding[0]]
    if ptr != "OpTypePointer" or space != "Input":
        raise InterfaceChanged(f"Expected a pointer to the {builtin} input")
    writes = [line[1:] for line in lines if line[0] == "OpStore"]
    normal_copy = None
    if stage in VECTORS or stage in GRIDS:
        read = ("OpLoad", [kind, query])
        if stage in GRIDS:
            read = _packed_grid(definitions, query, kind, builtin)
            kind = read[1][0]
        vector, fields = definitions[kind]
        if (
            vector != "OpTypeVector"
            or fields[1:] != ["3"]
            or definitions[fields[0]] != ("OpTypeFloat", ["32"])
        ):
            raise InterfaceChanged(f"Expected a float32 triplet for {builtin}")
        if len(writes) == 2:
            normal_copy = _normal_copy(definitions, kind, *writes.pop(0))
    elif stage not in _PACKED and definitions[kind] != ("OpTypeFloat", ["32"]):
        raise InterfaceChanged(f"Expected a float32 {builtin}")

    if len(writes) != 1 or writes[0][0] == normal_copy:
        raise InterfaceChanged(f"Expected one {builtin} write")
    op, (target, *values) = definitions[writes[0][1]]
    # DXC writes the entire one-field payload. Slang writes the color field.
    if op == "OpCompositeConstruct" and definitions[target][0] == "OpTypeStruct":
        (color,) = values
        op, (target, *values) = definitions[color]
    if op == "OpCompositeConstruct" and definitions[target][0] == "OpTypeVector":
        if stage in VECTORS or stage in GRIDS:
            returned = _vector_returned(definitions, read, values)
        else:
            scalar = definitions[target][1][0]
            if stage in _PACKED:
                bits = _packed_uint(definitions, query, kind, builtin)
                value = ("OpBitcast", [scalar, bits])
            else:
                value = ("OpLoad", [scalar, query])
            returned = any(definitions[key] == value for key in values)
        if returned:
            return query, normal_copy
    raise InterfaceChanged(f"{builtin} does not reach the returned color")


def _body(lines, definitions, function, stage, query, normal_copy):
    from tests.conformance.interface import InterfaceChanged

    from .vulkan_callables import _access, _index

    roots = {}
    initialized = {query} if query else set()
    hit = None
    reported = False
    for result, op, args in _instructions(lines, function):
        if op == "OpVariable":
            roots[result] = result
            if args[1] == "HitAttributeKHR":
                hit = result
            if args[1] in ("IncomingRayPayloadKHR", "IncomingCallableDataKHR") or (
                result == hit and STAGES.get(stage) in ("closest-hit", "any-hit")
            ):
                initialized.add(result)
            if len(args) == 3:
                if definitions[args[2]][0] != "OpConstantNull":
                    raise InterfaceChanged("Unexpected hit local initializer")
                initialized.add(result)
        elif op == "OpFunctionParameter":
            (argument,) = args
            if argument not in initialized or definitions[argument][1][1] != "Function":
                raise InterfaceChanged("Expected a local copy for the hit helper")
            roots[result] = argument
        elif op in ("OpAccessChain", "OpInBoundsAccessChain"):
            _access(args, definitions, None)
            roots[result] = roots[args[1]]
        elif op == "OpLoad":
            if len(args) != 2 or roots[args[1]] not in initialized:
                raise InterfaceChanged("Uninitialized hit shader data")
        elif op == "OpStore":
            root = roots[args[0]]
            if (
                query
                and args[0] != normal_copy
                and definitions[root][1][1] != "IncomingRayPayloadKHR"
            ):
                raise InterfaceChanged("Expected the hit query in the incoming payload")
            if len(args) != 2 or root == hit and (stage != "report" or reported):
                raise InterfaceChanged("Unexpected hit shader write")
            # A whole store or a store to the only field of a one-member
            # structure initializes all its components. A scalar store does not.
            pointer = definitions[args[0]][1][0]
            vector = definitions[pointer][1][1]
            if root == args[0] or definitions[vector][0] == "OpTypeVector":
                initialized.add(root)
        elif op == "OpReportIntersectionKHR":
            if stage != "report" or reported or hit not in initialized:
                raise InterfaceChanged(
                    "Expected one report after writing all hit attributes"
                )
            kind, (_, distance) = definitions[args[1]]
            if (
                kind != "OpConstant"
                or not 0.5 <= float(distance) <= 1.5
                or not 0 <= _index(args[2], definitions) <= 127
            ):
                raise InterfaceChanged(
                    "Hit distance or kind outside the procedural fixture"
                )
            reported = True
        elif (query and op == "OpDecorate") or (
            (stage in _PACKED or stage in GRIDS) and op == "OpBitwiseOr"
        ):
            # _query checked the unique decoration and the packed read.
            continue
        elif op == "OpVectorShuffle":
            if any(int(n) == 0xFFFFFFFF for n in args[3:]):
                raise InterfaceChanged("Undefined hit component")
        elif not op.startswith("OpType") and op not in _ALLOWED:
            raise InterfaceChanged(f"Unsupported hit operation {op}")
    if stage == "report" and not reported:
        raise InterfaceChanged("Missing procedural hit report")


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def expected(stage, seed):
    """Both four-word replies, result guards, hit and miss records, then log guards."""
    distance = _word(1)
    custom, geometry, primitive = 37, 0, 0
    if stage == "report":
        rgb = (0, 0, _word(1))
        alpha, detail = seed, 0
    else:
        sign = -1 if seed & 0x80000000 else 1
        rgb = (seed, _word(sign * -12.5), _word(sign * 6.75))
        alpha, detail = _word(1), 29
        if stage in _PACKED:
            if stage == "kind":
                value = detail = 98 if sign < 0 else 29
            elif stage == "flags":
                # Terminate on first hit + cull front or opaque + cull back.
                value = detail = 0x24 if sign < 0 else 0x11
            else:
                # The custom index is application data. The other three are positions
                # in the top level, the bottom level and the selected geometry.
                custom, instance, geometry, primitive = (
                    (82, 2, 4, 6) if sign < 0 else (37, 1, 3, 5)
                )
                detail = instance
                value = {
                    "custom-index": custom,
                    "instance-index": instance,
                    "geometry-index": geometry,
                    "primitive-index": primitive,
                }[stage]
            alpha = 0x3F800000 | value
        elif stage in DISTANCES:
            # The intersection records the incoming lower bound beside the hit.
            distance = _word(1.375 if sign < 0 else 0.625)
            detail = _word(0.125 if sign < 0 else 0.375)
            alpha = distance if stage == "current" else detail
        elif stage in VECTORS:
            alpha = seed
            if stage in ("origin", "object-origin"):
                vector = (
                    (-0.3125, 0.375, -0.1875) if sign < 0 else (0.125, -0.25, 0.0625)
                )
            else:
                vector = (0.25, -0.4375, 1.125) if sign < 0 else (0.1875, 0.3125, 0.875)
            if stage in OBJECT_VECTORS:
                # The instance is its own inverse. Only points receive its translation.
                x, y, z = vector
                vector = -x, -y, (2.0 if stage == "object-origin" else 0.0) - z
            rgb = tuple(map(_word, vector))
    # The observer records the hit attributes even when the payload carries
    # the launch index or size. Both rays must agree on the dispatch extent.
    reported = rgb
    point, extent = (0, 0, 0), (2, 1, 1)
    if stage in TRIANGLES:
        # At z = 1 the triangle's two coordinates equal the horizontal
        # components of the ray origin. The observer also sees the face.
        if sign < 0:
            x, y, start = map(_word, (0.625, 0.0625, 0.25))
            distance, detail = _word(1.5), 0xFE
        else:
            x, y, start = map(_word, (0.125, 0.375, 0.125))
            distance, detail = _word(1), 0xFF
        rgb, reported = (x, y, 0), (x, y, start)
    if stage in GRIDS:
        point, extent = (
            ((6, 3, 4), (12, 10, 8)) if sign < 0 else ((2, 5, 1), (7, 9, 11))
        )
        values = point if stage == "launch-index" else extent
        rgb = tuple(0x3F800000 | value for value in values)
        alpha = seed
    return (
        *rgb,
        alpha,
        *map(_word, (-17.25, 3.75, 21.625, -1.0)),
        *range(0x4E880008, 0x4E88000C),
        seed,
        1,
        *point,
        *extent,
        custom,
        primitive,
        geometry,
        *reported,
        distance,
        detail,
        1,
        *range(0x3C880011, 0x3C880017),
        1,
        0,
        0,
        *extent,
        *range(0x3C88001D, 0x3C880022),
    )
