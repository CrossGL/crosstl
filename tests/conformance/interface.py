"""The harness's buffer contract and its discovery in each target language.

Every conformance kernel reads storage buffers at slots 0 through n-1 and writes one at slot n, in the binding
namespace of its language: ``[[buffer(n)]]`` in Metal, ``register(tN)``/``register(uN)`` in HLSL, ``binding = N``
in GLSL and ``Binding N`` in descriptor set 0 in SPIR-V. A case whose source fixes another ABI, such as a kernel
whose output parameter precedes its inputs, gives the ordered slots of its inputs and output instead.

A case may also give the host one constants block, which it uploads byte for byte in the source's layout. The
artifact declares it as a ``constant``-address-space reference argument in Metal, a ``cbuffer`` or
``ConstantBuffer`` at ``register(bN)`` in HLSL, a ``uniform`` block with an explicit binding in GLSL, and a
``Uniform`` ``Block`` variable or a ``PushConstant`` variable in SPIR-V. Discovery reports where the artifact
expects the block; whether the translation kept the source's offsets is decided by execution, not here.

A Metal artifact whose program reads the size of a buffer takes it from another buffer, which its leading
``crosstl-buffer-sizes`` record names; the result's ``sizes`` say what the host stores there.

A translation that renumbers, adds or removes a resource changes the interface a host binds, so discovery raises
:class:`InterfaceChanged` instead of guessing from names.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path


class InterfaceChanged(ValueError):
    """The artifact does not expose the storage-buffer compute interface of its source."""


class WorkgroupSizeUnread(InterfaceChanged):
    """The module states its workgroup size in a form the harness does not read, such as slangc's ``LocalSizeId`` for a
    specialized one. That says nothing about the resources it binds."""


ENTRY_PATTERNS = {
    "metal": r"\bkernel\s+void\s+(\w+)\s*\(",
    "hlsl": r"\[numthreads\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\]\s*void\s+(\w+)",
    "glsl": r"\blayout\s*\(([^)]*\blocal_size_x(?:_id)?\b[^)]*)\)\s*in\s*;",
    "spirv": r'OpEntryPoint\s+GLCompute\s+%\S+\s+"([^"]+)"',
}

SCALAR_BYTES = {
    "int": 4,
    "uint": 4,
    "float": 4,
    "dword": 4,
    "bool": 4,
    "half": 2,
    "float16_t": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
}


def _single(pattern, text):
    found = list(re.finditer(pattern, text))
    if len(found) != 1:
        raise InterfaceChanged(f"Expected one compute entry point, found {len(found)}")
    return found[0]


def _strip_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)


def _native_push_constants(text, target):
    """Read the native arm of the generator's dual push-constant declaration.

    GLSL here is compiled for OpenGL and HLSL for DXIL. The Vulkan paths
    discover bindings from SPIR-V instead. Match only plain generated guards
    with the push declaration in the first arm. Leave other conditionals and
    potentially redefined macros to the normal, conservative interface checks.
    The compiler still receives the original, complete artifact.
    """
    if "push_constant" not in text:
        return text
    if target == "glsl":
        guard = "VULKAN"
        declaration = r"\blayout\s*\([^)]*\bpush_constant\b[^)]*\)\s*uniform\b"
    elif target == "hlsl":
        guard = "__spirv__"
        declaration = r"\[\[vk::push_constant\]\]\s*ConstantBuffer\s*<"
    else:
        return text
    if "\\\n" in text or re.search(
        rf"^[ \t]*#[ \t]*(?:include\b|(?:define|undef)\s+{guard}\b)", text, re.M
    ):
        return text
    pattern = rf"^#ifdef {guard}[ \t]*\n([^#]*)" r"^#else[ \t]*\n([^#]*)^#endif[ \t]*$"
    return re.sub(
        pattern,
        lambda m: m[2] if re.search(declaration, m[1]) else m[0],
        text,
        flags=re.M,
    )


def _parameter_list(text, start):
    depth, index = 1, start
    while depth and index < len(text):
        depth += {"(": 1, ")": -1}.get(text[index], 0)
        index += 1
    if depth:
        raise InterfaceChanged("Unterminated kernel parameter list")
    return text[start : index - 1]


def _slots(found, what, slots):
    """``slots``, the inputs' and the output's, when the artifact declares exactly those storage slots."""
    if sorted(found) != sorted(slots):
        raise InterfaceChanged(
            f"Expected {what} slots {sorted(slots)}, found {sorted(found)}"
        )
    return tuple(slots)


def _ordered_slots(input_count, slots):
    """The storage slots of the inputs, in order, followed by the output's."""
    if (
        not isinstance(input_count, int)
        or isinstance(input_count, bool)
        or input_count < 1
    ):
        raise InterfaceChanged("Expected a positive input-buffer count")
    if slots is None:
        return tuple(range(input_count + 1))
    slots = tuple(slots)
    if (
        len(slots) != input_count + 1
        or len(set(slots)) != len(slots)
        or not all(
            isinstance(slot, int) and not isinstance(slot, bool) and slot >= 0
            for slot in slots
        )
    ):
        raise InterfaceChanged(
            f"Expected {input_count + 1} distinct non-negative storage slots, found {slots}"
        )
    return slots


def _split_parameters(text):
    """Top-level comma-separated parameters; template arguments and attributes keep their commas."""
    parameters, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += {"(": 1, "<": 1, "[": 1, ")": -1, ">": -1, "]": -1}.get(char, 0)
        if char == "," and depth == 0:
            parameters.append(text[start:index])
            start = index + 1
    parameters.append(text[start:])
    return [parameter.strip() for parameter in parameters if parameter.strip()]


def _constants(found, expected, what):
    """The single constants block of an artifact, or ``None`` when the case has none."""
    if not expected:
        if found:
            raise InterfaceChanged(
                f"The artifact declares a constants block the host does not provide: {what} {found}"
            )
        return None
    if len(found) != 1:
        raise InterfaceChanged(f"Expected one constants block, found {what} {found}")
    return found[0]


_METAL_ELEMENT = re.compile(
    r"\b(char|uchar|short|ushort|half|int|uint|float|long|ulong)([24]?)\s*\*"
)
_METAL_SIZES = {"char": 1, "uchar": 1, "short": 2, "ushort": 2, "half": 2}
_METAL_SIZES.update({"int": 4, "uint": 4, "float": 4, "long": 8, "ulong": 8})


def _metal_sizes(records, buffers):
    """The buffers of ``records`` that hold another buffer's size: each ``slot``, the ``of`` slot, and the bytes that
    one ``unit`` of the size stands for."""
    sizes = []
    for name, record in records.items():
        if name not in buffers or record["buffer"] not in buffers:
            raise InterfaceChanged(f"The size buffer {name} or its buffer is missing")
        slot, _ = buffers.pop(name)
        measured, parameter = buffers[record["buffer"]]
        unit = 1
        if record["unit"] == "elements":
            element = _METAL_ELEMENT.search(parameter)
            if element is None:
                raise InterfaceChanged(f"Unknown element size of {parameter}")
            unit = _METAL_SIZES[element.group(1)] * int(element.group(2) or 1)
        sizes.append({"slot": slot, "of": measured, "unit": unit})
    return {"sizes": sizes} if sizes else {}


def _metal(text, group, constants, slots, size_records=None):
    entry = _single(ENTRY_PATTERNS["metal"], text)
    from . import metal_textures

    storage, blocks, textures = {}, [], []
    for parameter in _split_parameters(_parameter_list(text, entry.end())):
        resource = re.search(
            r"\[\[\s*(buffer|texture|sampler)\s*\(\s*(\d+)\s*\)\s*\]\]", parameter
        )
        if resource is None:
            continue
        kind, slot = resource.group(1), int(resource.group(2))
        if kind != "buffer":
            # The host binds textures and samplers as :mod:`.metal_textures` describes.
            textures.append(metal_textures.declaration(parameter))
        elif re.match(r"(?:const\s+)?constant\b[^&*]*&", parameter):
            blocks.append({"slot": slot, "kind": "uniform"})
        elif (
            encoded := metal_textures.argument_buffer(parameter, slot, text)
        ) is not None:
            # An argument buffer of textures and samplers, which the host fills with their resource IDs.
            textures.append(encoded)
        else:
            name = re.search(r"(\w+)\s*\[\[", parameter).group(1)
            storage[name] = (slot, parameter)
    sizes = _metal_sizes(size_records or {}, storage)
    block = _constants(blocks, constants, "Metal constant buffers")
    if block is not None and block["slot"] in slots:
        raise InterfaceChanged(
            "The Metal constants block shares a storage-buffer index"
        )
    return {
        "entry": entry.group(1),
        "group": group,
        "bindings": _slots(
            [slot for slot, _ in storage.values()], "Metal buffer", slots
        ),
        "constants": block,
        **sizes,
        **metal_textures.resources(textures),
    }


def _hlsl_stride(type_name, text):
    type_name = type_name.strip()
    vector = re.fullmatch(r"(\w+?)([1-4])?", type_name)
    if vector and vector.group(1) in SCALAR_BYTES:
        return SCALAR_BYTES[vector.group(1)] * int(vector.group(2) or 1)
    struct = re.search(
        rf"\bstruct\s+{re.escape(type_name)}\s*\{{(.*?)\}}\s*;", text, flags=re.S
    )
    if not struct:
        return None
    total = 0
    for field_type, count in re.findall(
        r"(\w+)\s+\w+\s*(?:\[\s*(\d+)\s*\])?\s*;", struct.group(1)
    ):
        size = _hlsl_stride(field_type, text)
        if size is None:
            return None
        total += size * int(count or 1)
    return total or None


HLSL_REGISTER = r"register\(\s*([a-z])(\d+)\s*(?:,\s*space(\d+)\s*)?\)"


def _hlsl_constant_buffers(text, expected):
    declared = re.findall(
        r"\b(?:cbuffer\s+\w+|ConstantBuffer\s*<\s*\w+\s*>\s+\w+)\s*:\s*"
        + HLSL_REGISTER,
        text,
    )
    if len(declared) != len(re.findall(r"\bcbuffer\b|\bConstantBuffer\s*<", text)):
        raise InterfaceChanged("An HLSL constant buffer has no explicit register")
    if expected is not None:
        slot, space = expected
        # Omitted spaces are space 0 in HLSL.
        if [(bank, index, group or "0") for bank, index, group in declared] != [
            ("b", str(slot), str(space))
        ]:
            raise InterfaceChanged(
                f"Expected one HLSL constant buffer at b{slot}, space{space}"
            )
        return [
            {"slot": slot, "kind": "uniform", "register": f"b{slot}", "space": space}
        ]
    blocks = []
    for register, slot, space in declared:
        if register != "b" or space not in ("", "0"):
            raise InterfaceChanged(
                f"Unexpected HLSL constant-buffer register {register}{slot}, space{space or 0}"
            )
        blocks.append({"slot": int(slot), "kind": "uniform", "register": f"b{slot}"})
    return blocks


def _hlsl_push_reference(text, operation):
    """DXC ignores the Vulkan attributes for DXIL. Only these two native
    probes may use an implicit CBV, checked against the compiled binding."""
    offset = {
        "push-constant": "",
        "push-constant-offset": r"\[\[vk::offset\(16\)\]\]\s*",
    }.get(operation)
    if (
        offset is None
        or "#" in text
        or len(re.findall(r"\bcbuffer\b|\bConstantBuffer\s*<", text)) != 1
        or not re.search(
            r"\bstruct\s+Constants\s*\{\s*"
            + offset
            + r"float\s+scale\s*;\s*float\s+bias\s*;\s*\}\s*;\s*"
            r"\[\[vk::push_constant\]\]\s*ConstantBuffer<Constants>\s+pc\s*;",
            text,
        )
    ):
        raise InterfaceChanged("Expected the native HLSL push-constant declaration")
    return {"slot": 0, "kind": "uniform", "register": "b0"}


def _hlsl(
    text,
    group,
    constants,
    slots,
    *,
    queue=None,
    cbv=None,
    sample_query=None,
    texture_slot=None,
):
    entry = _single(ENTRY_PATTERNS["hlsl"], text)
    from . import directx_resources

    implicit = isinstance(cbv, str)
    blocks = [] if implicit else _hlsl_constant_buffers(text, cbv)
    declared = directx_resources.declarations(text)
    registers = re.findall(HLSL_REGISTER, text)
    if len(registers) != len(declared) + len(blocks) or any(
        record["space"] for record in declared
    ):
        raise InterfaceChanged(f"Unexpected HLSL registers: {registers}")
    # The kernel's other resources bind as :mod:`.directx_resources` describes.
    buffers, extras = directx_resources.split(declared, slots)
    if texture_slot is not None:
        from .directx_texture_table import table_bindings

        extras = table_bindings(buffers, extras, texture_slot)
    if implicit:
        if extras or slots != (0, 1):
            raise InterfaceChanged("Expected only the two HLSL push probe buffers")
        blocks.append(_hlsl_push_reference(text, cbv))
    resources = {}
    for slot, record in buffers.items():
        kind, register, name = record["type"], record["register"], record["name"]
        writable = kind.startswith("RW")
        if (register, writable) not in {("t", False), ("u", True)}:
            raise InterfaceChanged(
                f"Register class {register} does not match {kind} {name}"
            )
        element = record["element"]
        resources[slot] = {
            "register": f"{register}{slot}",
            "name": name,
            "kind": "structured" if kind.endswith("StructuredBuffer") else "raw",
            "stride": _hlsl_stride(element, text) if element else 0,
        }
    bindings = _slots(list(resources), "HLSL register", slots)
    # The output, which the shader writes, is the UAV of the last slot.
    if resources[slots[-1]]["register"] != f"u{slots[-1]}":
        raise InterfaceChanged(f"The output buffer must be the UAV u{slots[-1]}")
    found = {
        "entry": entry.group(4),
        "group": tuple(int(entry.group(i)) for i in (1, 2, 3)),
        "bindings": bindings,
        "resources": [resources[slot] for slot in bindings],
        "constants": _constants(blocks, constants, "HLSL constant buffers"),
    }
    if queue is not None:
        if found["group"] != (1, 1, 1):
            raise InterfaceChanged("The HLSL counter probe requires one invocation")
        found["d3d12_queue"] = directx_resources.queue_record(buffers, extras, *queue)
    elif sample_query is not None:
        found["extras"] = [directx_resources.sample_query_record(extras, *sample_query)]
    elif extras:
        found["extras"] = directx_resources.records(extras, text)
    return found


def _glsl_group(text):
    """The work-group size of a GLSL compute shader's ``local_size`` input layouts.

    GLSL 4.60 section 4.4.1.1 allows the local size to be declared more than once in a shader when every
    declaration sets the same size; a generator repeats it so that a helper above ``main`` can read
    ``gl_WorkGroupSize``. Consistent redeclarations describe one entry point; differing ones are refused. A size
    given as a specialization constant id (``local_size_x_id``, GLSL 4.60 section 4.4.1.1, only for SPIR-V) counts
    as the default size 1: OpenGL rejects the shader, which then runs as SPIR-V at that size.
    """
    sizes = set()
    for found in re.finditer(ENTRY_PATTERNS["glsl"], text):
        size = {
            axis: int(value)
            for axis, value in re.findall(
                r"local_size_([xyz])\s*=\s*(\d+)", found.group(1)
            )
        }
        sizes.add(tuple(size.get(axis, 1) for axis in "xyz"))
    if len(sizes) != 1:
        raise InterfaceChanged(
            f"Expected one compute entry point, found {len(sizes)} local sizes"
        )
    return sizes.pop()


def _glsl(text, _group, constants, storage):
    size = dict(zip("xyz", _glsl_group(text)))
    blocks = re.findall(r"layout\s*\(([^)]*)\)\s*(?:\w+\s+)*buffer\b", text)
    slots = []
    for qualifiers in blocks:
        binding = re.search(r"\bbinding\s*=\s*(\d+)", qualifiers)
        if binding is None:
            raise InterfaceChanged("A GLSL storage block has no explicit binding")
        slots.append(int(binding.group(1)))
    uniform_blocks = []
    for qualifiers in re.findall(r"layout\s*\(([^)]*)\)\s*uniform\s+\w+\s*\{", text):
        binding = re.search(r"\bbinding\s*=\s*(\d+)", qualifiers)
        if re.search(r"\bpush_constant\b", qualifiers):
            uniform_blocks.append({"slot": None, "kind": "push"})
        elif binding is None:
            raise InterfaceChanged("A GLSL uniform block has no explicit binding")
        else:
            uniform_blocks.append({"slot": int(binding.group(1)), "kind": "uniform"})
    from . import glsl_resources

    # The host creates the samplers, images and atomic counters :mod:`.glsl_resources` describes.
    opaque = glsl_resources.declarations(text)
    if len(re.findall(r"\buniform\b", text)) != len(uniform_blocks) + len(opaque):
        raise InterfaceChanged(
            "The GLSL artifact declares uniforms the host does not provide"
        )
    return {
        "entry": "main",
        "group": (size.get("x", 1), size.get("y", 1), size.get("z", 1)),
        "bindings": _slots(slots, "GLSL storage binding", storage),
        "constants": _constants(uniform_blocks, constants, "GLSL uniform blocks"),
        **glsl_resources.resources(opaque, text),
    }


def _spirv_constant_blocks(text):
    """Variables of ``Uniform`` storage whose struct is a ``Block``, and ``PushConstant`` variables."""
    pointers = {
        name: (storage, pointee)
        for name, storage, pointee in re.findall(
            r"(%\S+)\s*=\s*OpTypePointer\s+(\w+)\s+(%\S+)", text
        )
    }
    blocks = set(re.findall(r"OpDecorate\s+(%\S+)\s+Block\b", text))
    found = {}
    for name, pointer, storage in re.findall(
        r"(%\S+)\s*=\s*OpVariable\s+(%\S+)\s+(Uniform|PushConstant)\b", text
    ):
        pointee = pointers.get(pointer, (None, None))[1]
        if storage == "PushConstant":
            found[name] = "push"
        elif pointee in blocks:
            found[name] = "uniform"
    return found


def _spirv_group(text, entry):
    """The work-group size of a SPIR-V compute entry point.

    A constant decorated ``BuiltIn WorkgroupSize`` overrides the ``LocalSize`` or ``LocalSizeId`` execution mode
    (SPIR-V 1.6, section 3.21, ``WorkgroupSize``). A specialization constant has the default value the module gives
    it. Only an explicit X-dimension override below changes the dispatch shape.
    """
    values = dict(
        re.findall(
            r"^\s*(%\S+)\s*=\s*Op(?:Spec)?Constant\s+%\S+\s+(\d+)\s*$", text, re.M
        )
    )

    def constant(parts, what):
        if not all(part in values for part in parts):
            raise WorkgroupSizeUnread(
                f"The SPIR-V {what} is not made of integer constants"
            )
        return tuple(int(values[part]) for part in parts)

    builtin = re.search(r"OpDecorate\s+(%\S+)\s+BuiltIn\s+WorkgroupSize\b", text)
    if builtin is not None:
        composite = re.search(
            rf"^\s*{re.escape(builtin.group(1))}\s*=\s*Op(?:Spec)?ConstantComposite\s+%\S+\s+"
            r"(%\S+)\s+(%\S+)\s+(%\S+)\s*$",
            text,
            re.M,
        )
        if composite is None:
            raise WorkgroupSizeUnread(
                "The SPIR-V workgroup size is not a constant composite"
            )
        return constant(composite.groups(), "workgroup size")
    mode = rf"OpExecutionMode\s+{re.escape(entry)}\s+LocalSize\s+(\d+)\s+(\d+)\s+(\d+)"
    size = re.search(mode, text)
    if size is not None:
        return tuple(int(size.group(i)) for i in (1, 2, 3))
    identified = re.search(
        rf"OpExecutionModeId\s+{re.escape(entry)}\s+LocalSizeId\s+(%\S+)\s+(%\S+)\s+(%\S+)",
        text,
    )
    if identified is None:
        raise WorkgroupSizeUnread("Missing literal SPIR-V workgroup size")
    return constant(identified.groups(), "LocalSizeId operands")


def _group_override(text, dimensions, constant, value):
    """glslang's uvec3(SpecId 0, 1, 1). Limit X to Vulkan's guaranteed minimum."""
    if type(value) is not int or not 1 <= value <= 128:
        raise InterfaceChanged("Specialized workgroup X must be an integer in 1..128")
    if len(dimensions) != 1 or "OpExecutionModeId" in text:
        raise InterfaceChanged("Expected one WorkgroupSize built-in")
    size = re.escape(dimensions[0])
    shape = re.search(
        rf"^\s*{size} = OpSpecConstantComposite (%\S+) {re.escape(constant)} (%\S+) (%\S+)$",
        text,
        re.M,
    )
    width = re.search(
        rf"^\s*{re.escape(constant)} = OpSpecConstant (%\S+) 1$", text, re.M
    )
    if not shape or not width:
        raise InterfaceChanged(
            "Expected a specialization of workgroup X alone, default 1"
        )
    scalar = re.escape(width[1])
    vector, y, z = shape.groups()
    if (
        not re.search(
            rf"^\s*{re.escape(vector)} = OpTypeVector {scalar} 3$", text, re.M
        )
        or not re.search(rf"^\s*{scalar} = OpTypeInt 32 0$", text, re.M)
        or any(
            not re.search(
                rf"^\s*{re.escape(axis)} = OpConstant {scalar} 1$", text, re.M
            )
            for axis in (y, z)
        )
    ):
        raise InterfaceChanged(
            "Expected an unsigned workgroup size with Y and Z fixed at 1"
        )
    return value


def _specialization_word(text, value, group_x):
    """Check the reflected ID and type. Vulkan silently ignores an absent ID."""
    ids = re.findall(r"^\s*OpDecorate (%\S+) SpecId (\d+)$", text, re.M)
    if len(ids) != 1 or ids[0][1] != "0":
        raise InterfaceChanged("Expected only specialization ID 0")
    # A specialized local size would invalidate the group count used by the host.
    dimensions = re.findall(r"^\s*OpDecorate (%\S+) BuiltIn WorkgroupSize$", text, re.M)
    if group_x:
        return _group_override(text, dimensions, ids[0][0], value)
    if "OpExecutionModeId" in text or any(
        not re.search(rf"^\s*{re.escape(name)} = OpConstantComposite ", text, re.M)
        for name in dimensions
    ):
        raise InterfaceChanged("Specialization requires a fixed workgroup size")
    # Booleans are VkBool32 values, including an explicit zero for false.
    kinds = {
        bool: ("OpTypeBool", "OpSpecConstant(?:True|False)", "I"),
        int: ("OpTypeInt 32 1", "OpSpecConstant", "i"),
        float: ("OpTypeFloat 32", "OpSpecConstant", "f"),
    }
    if type(value) not in kinds:
        raise InterfaceChanged("Expected a 32-bit specialization scalar")
    kind, instruction, fmt = kinds[type(value)]
    name = re.escape(ids[0][0])
    scalar = re.search(rf"^\s*{name} = {instruction} (%\S+)", text, re.M)
    if not scalar or not re.search(
        rf"^\s*{re.escape(scalar.group(1))} = {kind}$", text, re.M
    ):
        raise InterfaceChanged(f"Expected {kind} at specialization ID 0")
    try:
        return int.from_bytes(struct.pack("<" + fmt, value), "little")
    except (struct.error, OverflowError) as error:
        raise InterfaceChanged("Specialization value exceeds 32 bits") from error


def _spirv(text, _group, constants, slots):
    from . import vulkan_resources

    entry = _single(ENTRY_PATTERNS["spirv"], text)
    function = re.search(r"OpEntryPoint\s+GLCompute\s+(%\S+)", text).group(1)
    uniform = _spirv_constant_blocks(text)
    sets = dict(re.findall(r"OpDecorate\s+(%\S+)\s+DescriptorSet\s+(\d+)", text))
    bound = re.findall(r"OpDecorate\s+(%\S+)\s+Binding\s+(\d+)", text)
    # The host binds the images, samplers and texel buffers :mod:`.vulkan_resources` describes.
    opaque = vulkan_resources.declarations(text)
    named = {record["name"] for record in opaque}
    storage = [
        (name, int(value))
        for name, value in bound
        if name not in uniform and name not in named
    ]
    outside = sorted({int(sets.get(name, 0)) for name, _ in storage} - {0})
    if outside:
        raise InterfaceChanged(f"Unexpected storage-buffer descriptor sets {outside}")
    # A constants block outside descriptor set 0 records its ``set``; one in set 0 looks like every other language's.
    blocks = [
        {"slot": int(value), "kind": "uniform"}
        | ({"set": int(sets[name])} if int(sets.get(name, 0)) else {})
        for name, value in bound
        if uniform.get(name) == "uniform"
    ]
    blocks += [
        {"slot": None, "kind": "push"} for kind in uniform.values() if kind == "push"
    ]
    others = {(0, slot) for _, slot in storage}
    others |= {
        (block.get("set", 0), block["slot"])
        for block in blocks
        if block["kind"] == "uniform"
    }
    taken = [(record["set"], record["binding"]) for record in opaque]
    if len(taken) != len(set(taken)) or others & set(taken):
        raise InterfaceChanged(
            f"A SPIR-V image, sampler or texel buffer shares a binding: {sorted(taken)}"
        )
    found = {
        "entry": entry.group(1),
        "group": _spirv_group(text, function),
        "bindings": _slots([slot for _, slot in storage], "SPIR-V binding", slots),
        "constants": _constants(blocks, constants, "SPIR-V constant blocks"),
    }
    if opaque:
        found["resources"] = opaque
    if vulkan_resources.ordered(text):
        found["ordered"] = True
    return found


DISCOVER = {"metal": _metal, "hlsl": _hlsl, "glsl": _glsl, "spirv": _spirv}


def _fixed_local_size(text, expected, declared, group):
    """Require a literal Vulkan local size within the portable 128-lane limit."""
    if (
        not isinstance(expected, tuple)
        or len(expected) != 3
        or any(type(v) is not int or v < 1 for v in expected)
        or expected[1] == 1
        or expected[2] != 1
        or type(declared) is not int
        or declared != expected[0] * expected[1]
        or declared > 128
    ):
        raise InterfaceChanged(
            "Expected a fixed 2D local size matching the group width"
        )
    # A WorkgroupSize built-in overrides LocalSize. Check both when
    # both are present and never assume a specialization default.
    entry = re.search(r"OpEntryPoint\s+GLCompute\s+(%\S+)", text)[1]
    modes = re.findall(
        r"^\s*OpExecutionMode\s+(%\S+)\s+LocalSize\s+(\d+)\s+(\d+)\s+(\d+)\s*$",
        text,
        re.M,
    )
    if (
        group != expected
        or modes != [(entry, *map(str, expected))]
        or re.search(r"\b(?:OpSpecConstant\w*|SpecId|LocalSizeId)\b", text)
    ):
        raise InterfaceChanged(
            f"Expected literal SPIR-V local size {expected}, found {group}"
        )


def interface(
    path,
    target,
    source_group,
    constants=False,
    *,
    input_count=1,
    slots=None,
    omitted_input=False,
    spec_id_zero=None,
    specialize_group_x=False,
    d3d12_texture_slot=None,
    d3d12_queue=None,
    d3d12_cbv=None,
    d3d12_sample_query=None,
    vulkan_local_size=None,
):
    """Entry point, workgroup size, ordered storage slots and constants block of an artifact.

    ``input_count`` storage inputs occupy slots 0 through n-1, followed by the output at slot n; HLSL's are the
    registers of those numbers. ``slots``, when given, are instead the ``input_count + 1`` distinct slots of the
    inputs, in order, and of the output, and the result's ``bindings`` keep that order.

    ``vulkan_local_size`` opts an original SPIR-V program into a fixed two-dimensional group.
    Its dimensions must be explicit, match the reflected shape and multiply to ``source_group``.
    Without it all workgroups remain one-dimensional.

    ``omitted_input`` is for SPIR-V coverage probes that never read the harness's single input.
    The shader must bind only the output at slot 1 and leave slot 0 vacant. The host still
    supplies both buffers, keeping the same input and output guards as for ordinary probes.

    ``constants`` says whether the case gives the host a constants block; the result's ``constants`` is then the
    block's ``slot`` (``None`` for push constants) and ``kind`` (``uniform`` or ``push``), and ``None`` otherwise.
    """
    if vulkan_local_size is not None and (
        target != "spirv" or spec_id_zero is not None or specialize_group_x
    ):
        raise InterfaceChanged("A fixed 2D local size requires unspecialized Vulkan")
    options = {}
    if d3d12_sample_query is not None:
        if target != "hlsl" or input_count != 1 or slots is not None or constants:
            raise InterfaceChanged("Expected a direct HLSL sample query with one input")
        options["sample_query"] = d3d12_sample_query
    if d3d12_cbv is not None:
        if target != "hlsl" or not constants:
            raise InterfaceChanged("Expected an HLSL constants block")
        options["cbv"] = d3d12_cbv
    if d3d12_texture_slot is not None:
        if target != "hlsl" or input_count != 1 or constants or slots is not None:
            raise InterfaceChanged("Expected a texture table with one HLSL input")
        options["texture_slot"] = d3d12_texture_slot
    if d3d12_queue is not None:
        if target != "hlsl" or input_count != 3 or slots is not None or constants:
            raise InterfaceChanged(
                "Expected the HLSL probe input, queue and attached counter"
            )
        # Only the ordinary input and output use the harness's register
        # sequence. The other allocations share a single queue UAV.
        options["queue"] = d3d12_queue
        input_count = 1
    slots = _ordered_slots(input_count, slots)
    source = Path(path).read_text()
    text = _native_push_constants(_strip_comments(source), target)
    if target == "metal":
        # Imported here, because a worker process imports this module for every job it runs and never reads Metal text.
        from crosstl.translator.buffer_sizes import parse_buffer_size_header

        # The host fills the buffers this record names with the sizes of the buffers it binds.
        options["size_records"] = parse_buffer_size_header(source)
    if omitted_input:
        if target != "spirv" or slots != (0, 1):
            raise InterfaceChanged(
                "Only a single SPIR-V input at binding 0 can be omitted"
            )
        if re.search(r"\bOpDecorate\s+%\S+\s+Binding\s+0\b", text):
            raise InterfaceChanged("The omitted SPIR-V input binding 0 must be vacant")
    expected = slots[1:] if omitted_input else slots
    found = DISCOVER[target](text, (source_group, 1, 1), constants, expected, **options)
    if spec_id_zero is not None or specialize_group_x:
        if target != "spirv":
            raise InterfaceChanged("Specialization requires Vulkan")
        word = _specialization_word(text, spec_id_zero, specialize_group_x)
        found["specialization"] = word
        if specialize_group_x:
            found["group"] = (word, 1, 1)
    if omitted_input:
        found["bindings"] = slots
    block = found["constants"]
    if (
        target == "spirv"
        and block is not None
        and block.get("set", 0) == 0
        and block["slot"] in found["bindings"]
    ):
        raise InterfaceChanged(
            "The SPIR-V constants block shares a storage-buffer binding"
        )
    group = tuple(found["group"])
    if vulkan_local_size is not None:
        _fixed_local_size(text, vulkan_local_size, source_group, group)
    elif min(group) < 1 or group[1:] != (1, 1):
        raise InterfaceChanged(
            f"Only one-dimensional workgroups are supported, found {group}"
        )
    found["group"] = group
    found["bindings"] = tuple(found["bindings"])
    return found


def hlsl_reflected_strides(dumpbin):
    """Structured-buffer element sizes reported by ``dxc -dumpbin``, keyed by resource name."""
    strides = {}
    for name, body in re.findall(
        r";\s*Resource bind info for (\w+)\s*\n(.*?)\n;\s*\}\s*(?:\n|$)",
        dumpbin,
        flags=re.S,
    ):
        element = re.search(r"\$Element;\s*;\s*Offset:\s*\d+\s+Size:\s*(\d+)", body)
        if element:
            strides[name] = int(element.group(1))
    return strides
