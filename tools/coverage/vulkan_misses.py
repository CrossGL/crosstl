"""Validate one Vulkan miss record and predict both four-component replies."""

import struct

NAME = "ray-shader-record"
GROUP = "StorageClass.ShaderRecordBufferKHR"


def entry(text):
    """The selected stage may read one explicitly laid-out vec4 at byte zero."""
    from tests.conformance.interface import InterfaceChanged
    from tests.conformance.vulkan_resources import _definitions

    definitions = _definitions(text)
    lines = [
        line.split()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(";")
    ]
    entries = [line for line in lines if line[0] == "OpEntryPoint"]
    if len(entries) != 1 or entries[0][1] != "MissKHR":
        raise InterfaceChanged("Expected a single miss entry point")
    _, _, function, name, *slots = entries[0]
    caps = {line[1] for line in lines if line[0] == "OpCapability"}
    extensions = {line[1].strip('"') for line in lines if line[0] == "OpExtension"}
    if (
        caps - {"Shader"} != {"RayTracingKHR"}
        or extensions != {"SPV_KHR_ray_tracing"}
        or ["OpMemoryModel", "Logical", "GLSL450"] not in lines
    ):
        raise InterfaceChanged("Unexpected miss capabilities or memory model")

    variables = {}
    for key, (op, args) in definitions.items():
        if op != "OpVariable" or args[1] in ("Private", "Function"):
            continue
        pointer, storage = args[:2]
        if (
            storage not in ("IncomingRayPayloadKHR", "ShaderRecordBufferKHR")
            or len(args) != 2
            or key not in slots
            or storage in variables
        ):
            raise InterfaceChanged("Unexpected miss resource or initializer")
        kind, (space, structure) = definitions[pointer]
        shape, fields = definitions[structure]
        if (
            kind != "OpTypePointer"
            or space != storage
            or shape != "OpTypeStruct"
            or len(fields) != 1
        ):
            raise InterfaceChanged("Expected a single-member miss structure")
        vector, values = definitions[fields[0]]
        if (
            vector != "OpTypeVector"
            or values[1:] != ["4"]
            or definitions[values[0]] != ("OpTypeFloat", ["32"])
        ):
            raise InterfaceChanged("Expected a single four-component float miss field")
        variables[storage] = (key, structure)
    if len(variables) != 2:
        raise InterfaceChanged("Missing payload or shader record")
    record, block = variables["ShaderRecordBufferKHR"]
    payload, _ = variables["IncomingRayPayloadKHR"]
    # A validator accepting an undecorated structure does not establish
    # that its member starts directly after the shader group handle.
    layout = {
        tuple(line) for line in lines if line[0] in ("OpDecorate", "OpMemberDecorate")
    }
    if layout != {
        ("OpDecorate", block, "Block"),
        ("OpMemberDecorate", block, "0", "Offset", "0"),
    }:
        raise InterfaceChanged("Expected an explicit miss shader record at offset zero")
    _body(lines, definitions, function, record, payload)
    return name.strip('"')


def _body(lines, definitions, function, record, payload):
    """Allow direct copies and one wrapper passing an initialized payload, as emitted by DXC."""
    from tests.conformance.interface import InterfaceChanged

    initialized = {record, payload}
    roots = {}
    active = None
    helper = None
    for line in lines:
        result = line[0] if line[0].startswith("%") else ""
        op, *args = line[2:] if result else line
        if op == "OpFunction":
            if result != function and result != helper:
                raise InterfaceChanged("Unexpected miss helper")
            active = result
        elif op == "OpVariable":
            roots[result] = result
            if len(args) == 3:
                if definitions[args[2]][0] != "OpConstantNull":
                    raise InterfaceChanged("Unexpected miss local initializer")
                initialized.add(result)
        elif op == "OpFunctionCall":
            if (
                active != function
                or helper is not None
                or len(args) != 3
                or args[1] == function
                or args[2] not in initialized
                or args[2] == record
            ):
                raise InterfaceChanged("Expected a single initialized miss argument")
            helper = args[1]
        elif op == "OpFunctionParameter":
            if active != helper:
                raise InterfaceChanged("Unexpected miss argument")
            roots[result] = result
            initialized.add(result)
        elif op in ("OpAccessChain", "OpInBoundsAccessChain"):
            _, base, *indices = args
            kind = definitions[definitions[base][1][0]][1][1]
            for item in indices:
                mode, (_, value) = definitions[item]
                shape, fields = definitions[kind]
                if mode != "OpConstant" or not (
                    (shape == "OpTypeStruct" and len(fields) == 1 and value == "0")
                    or (shape == "OpTypeVector" and 0 <= int(value) < int(fields[1]))
                ):
                    raise InterfaceChanged("Unproven miss shader address")
                kind = fields[0]
            roots[result] = roots[base]
        elif op == "OpLoad":
            if len(args) != 2 or roots[args[1]] not in initialized:
                raise InterfaceChanged("Uninitialized miss data")
        elif op == "OpStore":
            if len(args) != 2 or roots[args[0]] == record:
                raise InterfaceChanged("Unexpected miss shader write")
            # A partial store does not initialize any other component.
            if roots[args[0]] == args[0]:
                initialized.add(args[0])
        elif op == "OpVectorShuffle":
            if any(not 0 <= int(n) < 0xFFFFFFFF for n in args[3:]):
                raise InterfaceChanged("Undefined miss component")
        elif not op.startswith(("OpType", "OpConstant")) and op not in _ALLOWED:
            raise InterfaceChanged(f"Unsupported miss operation {op}")


_ALLOWED = frozenset("""
OpCapability OpExtension OpMemoryModel OpEntryPoint OpSource OpSourceExtension
OpExtInstImport OpName OpMemberName OpDecorate OpMemberDecorate
OpLabel OpFunctionEnd OpReturn OpCompositeConstruct OpCompositeExtract
""".split())


def expected(seed, *, plain=False):
    """Eight returned words, guards, then both invocation records and their guards."""
    sign = -1 if seed & 0x80000000 else 1
    colors = [
        [seed, *map(_word, (sign * -12.5, sign * 6.75, sign * 2.5))],
        list(map(_word, (sign * -6.5, sign * 8.25, sign * -2.8125, sign * 13.5))),
    ]
    initial = [tuple(map(_word, (-63.0, 32.0, 19.0, -21.0)))] * 2
    if plain:
        # A constant opaque black reply must replace the incoming payload
        # completely in both slots, even when the seed changes sign.
        colors = [(0, 0, 0, _word(1))] * 2
        initial = [
            (seed, _word(-7.5), _word(6.75), _word(-19.0)),
            (_word(3.25), seed, _word(-12.5), _word(4.875)),
        ]
    words = [*colors[0], *colors[1], *range(0x4E880008, 0x4E88000C), seed, 2]
    for slot, color in enumerate(colors):
        words.extend((slot, 0, 0, 2, 1, 1))
        words.extend(initial[slot])
        words.extend(color)
    return (*words, *range(0x3C88001E, 0x3C880022))


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]
