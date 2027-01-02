"""Reflect the two guarded storage buffers and the sampled fragment's actual instructions."""

from collections import Counter

from . import vulkan_vertices as vertices

_SAMPLES = {
    "OpImageSampleImplicitLod",
    "OpImageSampleProjImplicitLod",
    "OpImageSampleDrefImplicitLod",
    "OpImageSampleProjDrefImplicitLod",
}

# Restrict the guard to rust-gpu's ordinary slice checks and its optional
# identity helper. No indirect pointer, further sample or extra memory operation
# can be inferred safe from a valid shader interface alone.
_INSTRUCTIONS = frozenset("""
    OpCapability OpExtension OpMemoryModel OpEntryPoint OpExecutionMode
    OpDecorate OpMemberDecorate OpTypeFloat OpTypeVector OpTypePointer
    OpTypeVoid OpTypeFunction OpTypeRuntimeArray OpTypeStruct OpVariable
    OpTypeInt OpConstant OpConstantComposite OpTypeBool OpTypeSampler
    OpTypeImage OpTypeSampledImage OpFunction OpLabel OpInBoundsAccessChain
    OpArrayLength OpULessThan OpSelectionMerge OpBranchConditional OpBranch
    OpReturn OpLoad OpFAdd OpCompositeConstruct OpSampledImage
    OpFunctionCall OpStore OpFunctionEnd OpFunctionParameter OpReturnValue
    """.split()) | _SAMPLES
_QUERIES = (
    _INSTRUCTIONS
    - _SAMPLES
    - {"OpFunctionCall", "OpFunctionParameter", "OpReturnValue"}
) | {
    "OpImageQueryLod",
    "OpCompositeExtract",
}


def _vec2(key, definitions):
    op, args = definitions[key]
    return (
        op == "OpTypeVector"
        and args[1:] == ["2"]
        and definitions[args[0]] == ("OpTypeFloat", ["32"])
    )


def _buffers(definitions, decorations, shadow, query):
    from tests.conformance.interface import InterfaceChanged

    # The comparison shaders can share one scalar slice type across both
    # bindings. Consume its layout decorations only after validating both.
    buffers, layouts = {}, set()
    for slot in ("0", "1"):
        bound = [key for op, key, *args in decorations if args == ["Binding", slot]]
        if len(bound) != 1:
            raise InterfaceChanged("Expected storage buffers at bindings 0 and 1")
        key = bound[0]
        op, args = definitions[key]
        if op != "OpVariable" or args[1:] != ["StorageBuffer"]:
            raise InterfaceChanged("Expected a storage buffer")
        _, block = definitions[args[0]][1]
        op, fields = definitions[block]
        if op != "OpTypeStruct" or len(fields) != 1:
            raise InterfaceChanged("Expected a single-member storage block")
        array = fields[0]
        op, elements = definitions[array]
        if op != "OpTypeRuntimeArray" or len(elements) != 1:
            raise InterfaceChanged("Expected a storage slice")
        if slot == "0" or shadow:
            correct = definitions[elements[0]] == ("OpTypeFloat", ["32"])
            stride = "4"
        elif query:
            correct = _vec2(elements[0], definitions)
            stride = "8"
        else:
            correct = vertices._vec4(elements[0], definitions)
            stride = "16"
        if not correct:
            raise InterfaceChanged("Unexpected sampling storage element type")
        required = {
            ("OpDecorate", key, "DescriptorSet", "0"),
            ("OpDecorate", key, "Binding", slot),
            ("OpDecorate", block, "Block"),
            ("OpMemberDecorate", block, "0", "Offset", "0"),
            ("OpDecorate", array, "ArrayStride", stride),
        }
        if not required <= decorations:
            raise InterfaceChanged("Unexpected sampling buffer set, offset or stride")
        layouts.update(required)
        buffers[key] = slot
        if slot == "0":
            decorations.discard(("OpDecorate", key, "NonWritable"))
    decorations.difference_update(layouts)
    return buffers


def _index(key, definitions):
    from tests.conformance.interface import InterfaceChanged

    kind, literal = definitions[key]
    if kind != "OpConstant" or definitions[literal[0]] not in vertices._INT:
        raise InterfaceChanged("Expected a constant sampling index")
    return literal[1]


def _query_result(stores, elements, definitions):
    from tests.conformance.interface import InterfaceChanged

    # rust-gpu lowers a Vec2 write to two scalar stores. Follow both
    # components back to the same query and require their original order.
    extracts = {
        key for key, (op, _) in definitions.items() if op == "OpCompositeExtract"
    }
    if len(extracts) != 2 or set(stores.values()) != extracts:
        raise InterfaceChanged("Expected both LOD query components exactly once")
    results = set()
    for pointer, value in stores.items():
        _, args = definitions[value]
        if len(args) != 3 or elements.get(pointer) != ("1", args[2]):
            raise InterfaceChanged("Unexpected LOD query component destination")
        results.add(args[1])
    if len(results) != 1:
        raise InterfaceChanged("Expected one source for both LOD query components")
    return results.pop()


def _accesses(lines, definitions, buffers, resources, color, uv, input_words, query):
    from tests.conformance.interface import InterfaceChanged

    image_loads = {r["name"] for r in resources}
    reads = {("0", str(i)) for i in range(input_words)}
    if uv:
        reads.update({("uv", "0"), ("uv", "1")})
    outputs = {("1", "0"), ("1", "1")} if query else {("1", "0")}
    arrays, elements, loads, stores = {}, {}, {}, {}
    for key, (op, args) in definitions.items():
        if op == "OpInBoundsAccessChain":
            if query and len(args) == 4 and arrays.get(args[1]) == "1":
                element, component = (_index(v, definitions) for v in args[2:])
                if element != "0" or component not in ("0", "1"):
                    raise InterfaceChanged("Expected a component of LOD output zero")
                elements[key] = "1", component
                continue
            if len(args) != 3:
                raise InterfaceChanged("Expected a single slice index")
            _, pointer, index = args
            value = _index(index, definitions)
            if pointer in buffers and value == "0":
                arrays[key] = buffers[pointer]
            elif pointer == uv and value in ("0", "1"):
                elements[key] = "uv", value
            elif pointer in arrays and (
                (arrays[pointer], value) in reads
                or (not query and (arrays[pointer], value) in outputs)
            ):
                elements[key] = arrays[pointer], value
            else:
                raise InterfaceChanged("Access outside the sampling input or output")
        elif op == "OpLoad":
            if len(args) != 2 or (
                args[1] not in image_loads and args[1] not in elements
            ):
                raise InterfaceChanged("Unexpected sampling read")
            loads[key] = elements.get(args[1], args[1])
    for line in lines:
        if line[0] == "OpStore":
            if len(line) != 3 or line[1] in stores:
                raise InterfaceChanged("Unexpected sampling store")
            stores[line[1]] = line[2]
    if (
        sorted(arrays.values()) != ["0", "1"]
        or Counter(elements.values()) != Counter([*reads, *outputs])
        or Counter(loads.values()) != Counter([*image_loads, *reads])
        or len(stores) != len(outputs) + 1
        or color not in stores
    ):
        raise InterfaceChanged(
            "Expected only the declared sampling inputs, one sample and one color"
        )
    stores.pop(color)
    if query:
        return _query_result(stores, elements, definitions), loads
    ((pointer, result),) = stores.items()
    if elements.get(pointer) != ("1", "0"):
        raise InterfaceChanged("Expected one write to output element zero")
    return result, loads


def _sample(
    lines,
    definitions,
    result,
    loads,
    records,
    varying,
    biased,
    projected,
    shadow,
    query,
):
    from tests.conformance import vulkan_resources as vk
    from tests.conformance.interface import InterfaceChanged

    op, args = definitions[result]
    if op == "OpFunctionCall" and len(args) == 3:
        # spirv-std passes the texel through a one-argument identity helper.
        parameter = [
            key for key, (op, _) in definitions.items() if op == "OpFunctionParameter"
        ]
        returns = [line[1:] for line in lines if line[0] == "OpReturnValue"]
        if len(parameter) != 1 or returns != [parameter]:
            raise InterfaceChanged("Expected the sampled texel unchanged")
        op, args = definitions[args[2]]
    if query:
        expected = "OpImageQueryLod"
    elif shadow and projected:
        expected = "OpImageSampleProjDrefImplicitLod"
    elif shadow:
        expected = "OpImageSampleDrefImplicitLod"
    elif projected:
        expected = "OpImageSampleProjImplicitLod"
    else:
        expected = "OpImageSampleImplicitLod"
    if (
        op != expected
        or len(args) != 3 + shadow + 2 * biased
        or sum(
            kind in _SAMPLES or kind == "OpImageQueryLod"
            for kind, _ in definitions.values()
        )
        != 1
    ):
        if query:
            raise InterfaceChanged("Expected one LOD query on the sampled image")
        raise InterfaceChanged(
            "Expected one implicit-LOD texture sample with the requested operands"
        )
    if shadow and loads.get(args[3]) != ("0", "2"):
        raise InterfaceChanged("Expected the reference read from the third input word")
    bias_slot = str(2 + projected + shadow)
    if biased and (args[-2] != "Bias" or loads.get(args[-1]) != ("0", bias_slot)):
        raise InterfaceChanged("Expected the bias read from the final sampling input")
    # Bind the operation itself to the reflected resources. A read of an
    # otherwise unused descriptor is not evidence that the sample used it.
    names = {item["type"]: item["name"] for item in records}
    if vk.COMBINED in names:
        if loads.get(args[1]) != names[vk.COMBINED]:
            raise InterfaceChanged("Expected the combined sampled image")
    else:
        op, values = definitions[args[1]]
        if op != "OpSampledImage" or [loads.get(v) for v in values[1:]] != [
            names[vk.SAMPLED],
            names[vk.SAMPLER],
        ]:
            raise InterfaceChanged("Expected the separate image and sampler")
    op, coordinates = definitions[args[2]]
    if op != "OpCompositeConstruct" or len(coordinates) != 3 + projected:
        raise InterfaceChanged("Unexpected sample coordinate width")
    if projected and loads.get(coordinates[3]) != ("0", "3" if shadow else "2"):
        raise InterfaceChanged(
            "Expected the divisor read from the last coordinate word"
        )
    used = set()
    for axis, key in enumerate(coordinates[1:3]):
        inputs = [key]
        if varying:
            op, args = definitions[key]
            if op != "OpFAdd" or len(args) != 3:
                raise InterfaceChanged("Expected a varying sample coordinate")
            inputs = args[1:]
        # Let a swapped axis reach the device and fail the independent texel check.
        if any(loads.get(k) in (("0", "2"), ("0", "3"), ("0", "4")) for k in inputs):
            raise InterfaceChanged(
                "Unexpected divisor, depth reference or bias in the sample numerators"
            )
        sources = {loads[k][0] for k in inputs if k in loads}
        if sources != ({"0", "uv"} if varying else {"0"}):
            raise InterfaceChanged("Unexpected sampling coordinate source")
        # Axis exchanges can preserve both LODs on a square texture.
        if query and any(loads[k][1] != str(axis) for k in inputs):
            raise InterfaceChanged("Unexpected LOD query coordinate order")
        used.update(inputs)
    if len(used) != (4 if varying else 2):
        raise InterfaceChanged("Expected each coordinate input exactly once")


def _unique(lines, *kinds):
    from tests.conformance.interface import InterfaceChanged

    annotations = [tuple(line) for line in lines if line[0] in kinds]
    distinct = set(annotations)
    if len(annotations) != len(distinct):
        raise InterfaceChanged("Duplicate sampling annotation")
    return distinct


def entry(
    text,
    symbol,
    image,
    sampler,
    *,
    varying,
    biased=False,
    projected=False,
    shadow=False,
    query=False,
):
    """Validate the exact spirv-val-checked module before granting access to resources."""
    from tests.conformance import vulkan_resources as resources
    from tests.conformance.interface import InterfaceChanged

    lines = [
        line.split()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(";")
    ]
    allowed = _QUERIES if query else _INSTRUCTIONS
    if any(
        (line[2] if line[0].startswith("%") else line[0]) not in allowed
        for line in lines
    ):
        raise InterfaceChanged("Unexpected sampling instruction")
    entries = [line for line in lines if line[0] == "OpEntryPoint"]
    if (
        len(entries) != 1
        or len(entries[0]) != 5 + varying
        or entries[0][1] != "Fragment"
    ):
        raise InterfaceChanged("Expected one fragment stage with a single color")
    _, _, function, name, *slots = entries[0]
    header = _unique(
        lines, "OpCapability", "OpExtension", "OpMemoryModel", "OpExecutionMode"
    )
    expected_header = {
        ("OpCapability", "Shader"),
        ("OpCapability", "VulkanMemoryModel"),
        ("OpExtension", '"SPV_KHR_vulkan_memory_model"'),
        ("OpMemoryModel", "Logical", "Vulkan"),
        ("OpExecutionMode", function, "OriginUpperLeft"),
    }
    if query:
        if biased or shadow or projected:
            raise InterfaceChanged("Expected an unmodified 2D LOD query")
        expected_header.add(("OpCapability", "ImageQuery"))
    if name != f'"{symbol}"' or header != expected_header:
        raise InterfaceChanged("Unexpected sampling entry point, mode or capability")
    definitions = resources._definitions(text)
    if any(op == "OpVariable" and len(args) != 2 for op, args in definitions.values()):
        raise InterfaceChanged("Unexpected sampling initializer")
    decorations = _unique(lines, "OpDecorate", "OpMemberDecorate")
    if shadow or query:
        if (image, sampler) not in ((8, 9), (2, 3)):
            raise InterfaceChanged("Expected separate image and sampler bindings")
        depth = "1" if shadow else "2"
        images = [args for op, args in definitions.values() if op == "OpTypeImage"]
        if (
            len(images) != 1
            or images[0][1:] != ["2D", depth, "0", "0", "1", "Unknown"]
            or definitions[images[0][0]] != ("OpTypeFloat", ["32"])
        ):
            raise InterfaceChanged(
                "Expected one sampled 2D image with the requested depth mode"
            )
    buffers = _buffers(definitions, decorations, shadow, query)
    records = resources.declarations(text)
    expected = (
        [(image, resources.COMBINED)]
        if sampler is None
        else sorted(((image, resources.SAMPLED), (sampler, resources.SAMPLER)))
    )
    if [(r["binding"], r["type"]) for r in records] != expected:
        raise InterfaceChanged("Unexpected sampling descriptors")
    texel_format = "depth32f" if shadow else "rgba32f"
    for record in records:
        key = record["name"]
        if (
            record["count"] != 1
            or record["set"]
            or bool(record.get("compares")) != shadow
            or (
                record["type"] != resources.SAMPLER
                and (record["dimension"] != "2D" or record["format"] != texel_format)
            )
        ):
            raise InterfaceChanged(
                "Unexpected sampling image format or comparison mode"
            )
        decorations.discard(("OpDecorate", key, "DescriptorSet", "0"))
        decorations.discard(("OpDecorate", key, "Binding", str(record["binding"])))
    variables = {key for key, (op, _) in definitions.items() if op == "OpVariable"}
    if variables != {
        *slots,
        *buffers,
        *(r["name"] for r in records),
    } or decorations != {("OpDecorate", slot, "Location", "0") for slot in slots}:
        raise InterfaceChanged("Unexpected sampling variable or decoration")
    color = uv = None
    for slot in slots:
        pointer, storage = definitions[slot][1]
        kind = definitions[pointer][1][1]
        if storage == "Output" and vertices._vec4(kind, definitions):
            color = slot
        if storage == "Input" and _vec2(kind, definitions):
            uv = slot
    if not color or bool(uv) != varying:
        raise InterfaceChanged("Expected one vec4 color and the requested coordinates")
    result, loads = _accesses(
        lines,
        definitions,
        buffers,
        records,
        color,
        uv,
        2 + projected + shadow + biased,
        query,
    )
    _sample(
        lines,
        definitions,
        result,
        loads,
        records,
        varying,
        biased,
        projected,
        shadow,
        query,
    )
    return records
