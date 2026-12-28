"""Import isolated rust-gpu image reads written with inline SPIR-V.

spirv-std lacks a buffer fetch without Lod and a sampler for a 1D array.
Subpass reads require a constant zero coordinate even in unoptimized modules.
Accept a single image operation whose complete data flow is named loads,
an optional sampled image, and one store to the declared result. Leave every
other instruction or operand form to the normal inline assembly refusal.
"""

from __future__ import annotations

import re

_ID = re.compile(r"%[a-zA-Z_0-9]+")
_REGISTER = re.compile(
    r"([A-Za-z_]\w*)\s*=\s*in\s*\(\s*reg\s*\)\s*(&\s*(?:mut\s+)?)?([A-Za-z_]\w*)"
)
_COORDINATES = {
    "texture1D": "float",
    "texture2D": "vec2",
    "texture3D": "vec3",
    "textureCube": "vec3",
    "texture1DArray": "vec2",
    "texture2DArray": "vec3",
    "textureCubeArray": "vec4",
}


def _parse(converter, body):
    lines, operands = [], {}
    parts = body.strip().removesuffix(",").split(",")
    for part in parts:
        part = part.strip()
        if not operands and re.fullmatch(r'"[^"\\]+"', part):
            lines.append(part[1:-1].split())
            continue
        binding = _REGISTER.fullmatch(part)
        if not binding:
            return None
        slot, borrow, raw = binding.groups()
        key = "{" + slot + "}"
        name = converter.resolve_name_alias(raw)
        value_type = converter.lookup_direct_value_type(name)
        if key in operands or not value_type:
            return None
        operands[key] = (
            name,
            (borrow or "").replace(" ", ""),
            converter.map_type(value_type),
        )
    if len(lines) < 4:
        return None
    *inputs, operation, store = lines
    if len(store) != 3 or store[0] != "OpStore":
        return None
    _, output, result = store
    if (
        output not in operands
        or operation[:2] != [result, "="]
        or not _ID.fullmatch(result)
    ):
        return None
    target, borrow, value_type = operands.pop(output)
    if borrow != "&mut" or operation[3:4] != ["typeof*" + output]:
        return None
    return target, value_type, operation, inputs, operands


def _subpass_read(target, value_type, operation, inputs, operands):
    """An attachment load with an OpConstantNull coordinate and no image operands."""
    if len(operation) != 6 or len(inputs) != 2 or len(operands) != 2:
        return None
    image, zero = operation[4:]
    load, constant = inputs
    if (
        not _ID.fullmatch(image)
        or not _ID.fullmatch(zero)
        or len({image, zero, operation[0]}) != 3
        or len(load) != 5
        or load[:4] != [image, "=", "OpLoad", "_"]
        or len(constant) != 4
        or constant[:3] != [zero, "=", "OpConstantNull"]
        or not constant[3].startswith("typeof*")
    ):
        return None
    texture, coordinate = load[4], constant[3].removeprefix("typeof*")
    if set(operands) != {texture, coordinate}:
        return None
    attachment, borrow, kind = operands[texture]
    _, by_ref, vector = operands[coordinate]
    types = {"subpassInput": "vec4", "isubpassInput": "ivec4", "usubpassInput": "uvec4"}
    if borrow or types.get(kind) != value_type or by_ref != "&" or vector != "ivec2":
        return None
    return f"{target} = subpassLoad({attachment})"


def _loads(target, operation, inputs, operands):
    result = operation[0]
    loads = {}
    sampled = None
    for line in inputs:
        if len(line) < 2 or line[1] != "=" or not _ID.fullmatch(line[0]):
            return None
        identifier = line[0]
        if (
            identifier == result
            or identifier in loads
            or (sampled and identifier == sampled[0])
        ):
            return None
        if len(line) == 5 and line[2:4] == ["OpLoad", "_"] and line[4] in operands:
            loads[identifier] = operands.pop(line[4])
        elif (
            len(line) == 6 and line[2:4] == ["OpSampledImage", "_"] and sampled is None
        ):
            image, sampler = line[4:]
            if image not in loads or sampler not in loads:
                return None
            sampled = (identifier, image, sampler)
        else:
            return None
    if operands or any(name == target for name, _, _ in loads.values()):
        return None
    return loads, sampled


def spirv_image_read(converter, expr):
    if len(expr.args) != 1 or not isinstance(expr.args[0], str):
        return None
    parsed = _parse(converter, expr.args[0])
    if parsed is None:
        return None
    target, value_type, operation, inputs, operands = parsed
    if operation[2] == "OpImageRead":
        return _subpass_read(*parsed)
    if value_type != "vec4":
        return None
    bindings = _loads(target, operation, inputs, operands)
    if bindings is None:
        return None
    loads, sampled = bindings
    if operation[2] == "OpImageFetch" and len(operation) == 6 and sampled is None:
        image, coord = operation[4:]
        if set(loads) != {image, coord}:
            return None
        texture, source, kind = loads[image]
        coordinate, reference, scalar = loads[coord]
        if (
            source
            or kind != "samplerBuffer"
            or reference != "&"
            or scalar not in ("int", "uint")
        ):
            return None
        call = converter.format_resource_method_call("fetch", texture, [coordinate])
    elif operation[2] == "OpImageSampleExplicitLod" and len(operation) == 8 and sampled:
        source, coord, operand, level = operation[4:]
        identifier, image, sampler = sampled
        if (
            operand != "Lod"
            or source != identifier
            or set(loads) != {image, sampler, coord, level}
        ):
            return None
        texture, by_ref, kind = loads[image]
        state, smp_ref, sampler_type = loads[sampler]
        coordinate, reference, shape = loads[coord]
        lod, level_ref, scalar = loads[level]
        if (
            by_ref
            or smp_ref not in ("", "&")
            or sampler_type != "sampler"
            or reference != "&"
            or shape != _COORDINATES.get(kind)
            or level_ref != "&"
            or scalar != "float"
        ):
            return None
        call = converter.format_resource_method_call(
            "sample_by_lod", texture, [state, coordinate, lod]
        )
    else:
        return None
    return f"{target} = {call}" if call else None
