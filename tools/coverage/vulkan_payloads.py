"""Check Vulkan ray callers before tracing against a single fixed miss record."""

import math
import struct

NAME = "ray-payload"
GROUP = "StorageClass.RayPayloadKHR OpTraceRayKHR"


def separate_registers(language, source):
    """These native register classes share index zero but need distinct Vulkan slots."""
    return (
        language in ("hlsl", "slang")
        and "vk::" not in source
        and source.count("register(") == 2
        and "RaytracingAccelerationStructure scene : register(t0);"
        in source.splitlines()
        and "RWStructuredBuffer<float> outp : register(u0);" in source.splitlines()
    )


def scene_first(row, part):
    """CrossGL allocates distinct bindings in declaration order for these inputs.

    The standalone output fixture has an explicit output-first layout, even
    when the native comparison happens to use the two register classes.
    """
    return bool(
        part
        and row.direction != "output"
        and (row.into or row.feature.language) in ("rust", "slang", "spirv")
        and separate_registers(row.feature.language, row.sources[0])
    )


def entry(text, *, scene_first=False, rust=False):
    """Return the checked entry and any additional device feature requirement."""
    from tests.conformance.interface import InterfaceChanged
    from tests.conformance.vulkan_resources import _definitions

    from .vulkan_callables import _WORDS, _rust_body

    definitions = _definitions(text)
    lines = [
        line.split()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(";")
    ]
    entries = [s for s in lines if s[0] == "OpEntryPoint"]
    if len(entries) != 1 or entries[0][1] != "RayGenerationKHR":
        raise InterfaceChanged("Expected one ray generation entry")
    _, _, function, name, *slots = entries[0]
    caps = {s[1] for s in lines if s[0] == "OpCapability"}
    extensions = {s[1].strip('"') for s in lines if s[0] == "OpExtension"}
    query = "RayQueryKHR" in caps
    required = {"RayTracingKHR"}
    if rust:
        required.add("VulkanMemoryModel")
    needed = {"SPV_KHR_ray_tracing"}
    if query:
        needed.add("SPV_KHR_ray_query")
    if (
        caps - {"Shader", "RayQueryKHR"} != required
        or extensions - {"SPV_KHR_storage_buffer_storage_class"} != needed
        or ["OpMemoryModel", "Logical", "Vulkan" if rust else "GLSL450"] not in lines
    ):
        raise InterfaceChanged("Unexpected ray generation capabilities or memory model")
    resources = {}
    for key, (op, args) in definitions.items():
        if op != "OpVariable" or args[1] in ("Function", "Private"):
            continue
        pointer, storage = args
        if (
            storage not in ("StorageBuffer", "UniformConstant", "RayPayloadKHR")
            or storage in resources
            or key not in slots
        ):
            raise InterfaceChanged("Unexpected ray resource or missing entry interface")
        kind, (space, shape) = definitions[pointer]
        if kind != "OpTypePointer" or space != storage:
            raise InterfaceChanged("Unexpected ray resource pointer")
        resources[storage] = key, shape
    if len(resources) != 3:
        raise InterfaceChanged("Expected one output, scene and payload")
    scene, accel = resources["UniformConstant"]
    payload, structure = resources["RayPayloadKHR"]
    result, block = resources["StorageBuffer"]
    if (
        definitions[accel] != ("OpTypeAccelerationStructureKHR", [])
        or definitions[structure][0] != "OpTypeStruct"
        or definitions[block][0] != "OpTypeStruct"
    ):
        raise InterfaceChanged(
            "Expected an acceleration structure, payload and result block"
        )
    (color,) = definitions[structure][1]
    (array,) = definitions[block][1]
    kind, (scalar, width) = definitions[color]
    output, (word,) = definitions[array]
    if (
        kind != "OpTypeVector"
        or width != "4"
        or definitions[scalar] != ("OpTypeFloat", ["32"])
        or output != "OpTypeRuntimeArray"
        or definitions[word] not in _WORDS
    ):
        raise InterfaceChanged(
            "Expected a four-component float payload and 32-bit result words"
        )
    layout = {
        ("OpDecorate", result, "DescriptorSet", "0"),
        ("OpDecorate", result, "Binding", "1" if scene_first else "0"),
        ("OpDecorate", scene, "DescriptorSet", "0"),
        ("OpDecorate", scene, "Binding", "0" if scene_first else "1"),
        ("OpDecorate", block, "Block"),
        ("OpMemberDecorate", block, "0", "Offset", "0"),
        ("OpDecorate", array, "ArrayStride", "4"),
    }
    actual = {tuple(s) for s in lines if s[0] in ("OpDecorate", "OpMemberDecorate")}
    extra = actual - layout - {("OpDecorate", payload, "Location", "0")}
    if not layout <= actual or any(
        item[2:] != ("ArrayStride", "4")
        or definitions[item[1]] != ("OpTypePointer", ["StorageBuffer", word])
        for item in extra
    ):
        raise InterfaceChanged("Unexpected scene, output or payload binding")
    if rust:
        lines = _rust_body(lines, definitions, result)
    _body(lines, definitions, function, scene, payload, result, array)
    return name.strip('"'), query


def _address(args, addresses, definitions, array):
    from tests.conformance.interface import InterfaceChanged

    from .vulkan_callables import _index

    address = addresses[args[1]]
    kind = definitions[definitions[args[1]][1][0]][1][1]
    for item in args[2:]:
        i = _index(item, definitions)
        shape, fields = definitions[kind]
        if shape == "OpTypeStruct" and 0 <= i < len(fields):
            kind = fields[i]
        elif (shape == "OpTypeVector" and 0 <= i < int(fields[1])) or (
            kind == array and 0 <= i < 8
        ):
            kind = fields[0]
        else:
            raise InterfaceChanged("Address outside the ray fixture")
        address = (*address, i)
    return address


def _trace(args, values, definitions, scene, payload):
    from tests.conformance.interface import InterfaceChanged

    from .vulkan_callables import _index

    if (
        len(args) != 11
        or values[args[0]] != scene
        or args[10] != payload
        or [_index(x, definitions) for x in args[1:6]]
        not in ([0, 255, 0, 1, 0], [1, 255, 0, 1, 0])
    ):
        raise InterfaceChanged("Unproven scene, flags, mask or ray table address")
    origin, near, direction, far = (values[x] for x in args[6:10])
    if (
        len(origin) != 3
        or len(direction) != 3
        or not all(
            isinstance(x, float) and math.isfinite(x)
            for x in (*origin, near, *direction, far)
        )
        or not any(direction)
        or not 0 <= near <= far
    ):
        raise InterfaceChanged("Unproven ray direction or range")


def _body(lines, definitions, function, scene, payload, result, array):
    """Check straight-line accesses and the actual arguments passed to OpTraceRayKHR.

    The inactive scene makes the mask and hit record addressing invisible
    to the observer. Verify these operands before dispatch. Follow the
    front ends' copies of RayDesc and the payload, including the four
    constructor arguments passed by value in Slang or by pointer in DXC.
    The miss shader's reply is opaque. Only the device supplies it.
    """
    from tests.conformance.interface import InterfaceChanged

    from .vulkan_callables import _index

    payload_type = definitions[definitions[payload][1][0]][1][1]
    addresses = {}
    values = {}
    assigned = {}
    functions = {}
    active = None
    for line in lines:
        key = line[0] if line[0].startswith("%") else ""
        op, *args = line[2:] if key else line
        if op == "OpFunction":
            active = functions[key] = []
        elif op == "OpFunctionEnd":
            active = None
        elif active is not None:
            active.append((key, op, args))
        elif op == "OpVariable":
            addresses[key] = (key,)
        elif op == "OpConstant":
            values[key] = (
                float(args[1])
                if definitions[args[0]][0] == "OpTypeFloat"
                else int(args[1])
            )
        elif op == "OpConstantComposite":
            values[key] = tuple(values[x] for x in args[1:])
        elif op == "OpConstantNull" and args == [payload_type]:
            # DXC initializes its private payload before assigning the color.
            values[key] = ((0.0,) * 4,)
        elif not op.startswith("OpType") and op not in _HEADER:
            raise InterfaceChanged(f"Unexpected ray declaration {op}")

    def read(address, kind):
        if address in assigned:
            return assigned[address]
        shape, fields = definitions[kind]
        if shape == "OpTypeVector" and int(fields[1]) in (3, 4):
            return tuple(read((*address, i), fields[0]) for i in range(int(fields[1])))
        if shape == "OpTypeStruct" and len(fields) in (1, 4):
            return tuple(read((*address, i), field) for i, field in enumerate(fields))
        raise InterfaceChanged("Ray parameter read before a complete assignment")

    def store(address, value):
        if isinstance(value, tuple):
            for i, part in enumerate(value):
                store((*address, i), part)
        else:
            assigned[address] = value

    def run(symbol, arguments):
        if symbol not in functions:
            raise InterfaceChanged("Expected a single use of each ray helper")
        params = iter(arguments)
        for key, op, args in functions.pop(symbol):
            if op == "OpFunctionParameter":
                actual = next(params, None)
                if actual in addresses:
                    addresses[key] = addresses[actual]
                else:
                    values[key] = values[actual]
            elif op == "OpFunctionCall":
                if len(args) not in (2, 6):
                    raise InterfaceChanged("Unexpected ray helper arguments")
                values[key] = run(args[1], args[2:])
            elif op == "OpLabel":
                continue
            elif op == "OpVariable" and args[1:] == ["Function"]:
                addresses[key] = (key,)
            elif op in ("OpAccessChain", "OpInBoundsAccessChain"):
                addresses[key] = _address(args, addresses, definitions, array)
            elif op == "OpStore" and len(args) == 2:
                address = addresses[args[0]]
                if address[0] == result:
                    if len(address) != 3 or address[1] != 0:
                        raise InterfaceChanged("Expected one output word")
                else:
                    store(address, values[args[1]])
            elif op == "OpLoad" and len(args) == 2:
                address = addresses[args[1]]
                values[key] = scene if address == (scene,) else read(address, args[0])
            elif op == "OpCompositeConstruct":
                values[key] = tuple(values[x] for x in args[1:])
            elif op == "OpCompositeExtract" and len(args) == 3:
                values[key] = values[args[1]][int(args[2])]
            elif op == "OpShiftRightLogical":
                values[key] = _index(key, definitions)
            elif op == "OpBitcast":
                # The returned float may become a raw buffer word. A
                # bitcast used in an address must separately pass _index.
                values[key] = None
            elif op == "OpTraceRayKHR":
                _trace(args, values, definitions, scene, payload)
                read((payload,), payload_type)
                store((payload,), ((None,) * 4,))
            elif op == "OpReturnValue":
                return values[args[0]]
            elif op != "OpReturn":
                raise InterfaceChanged(f"Unexpected ray instruction {op}")

    if len(functions) > 3:
        raise InterfaceChanged("Unexpected ray generation helper graph")
    run(function, [])
    if functions:
        raise InterfaceChanged("Unexpected unused ray helper")


_HEADER = frozenset("""
OpCapability OpExtension OpMemoryModel OpEntryPoint OpSource OpSourceExtension
OpExtInstImport OpName OpMemberName OpDecorate OpMemberDecorate
""".split())


def expected(seed):
    """Caller answer and guards, then the independent miss audit and its guards."""

    def word(value):
        return struct.unpack("<I", struct.pack("<f", value))[0]

    launch = (0, 0, 0, 1, 1, 1)
    incoming = (0, 0, 0, 0)
    reply = (seed, word(-12.5), word(6.75), word(2.5))
    origin = (0, 0, 0)
    direction = (0, 0, word(1.0))
    bounds_and_flags = (0, word(100.0), 0)
    return (
        seed,
        *range(0x4E880001, 0x4E880008),
        seed,
        1,  # invocation count
        *launch,
        *incoming,
        *reply,
        *origin,
        *direction,
        *bounds_and_flags,
        *range(0x3C880019, 0x3C880022),
    )
