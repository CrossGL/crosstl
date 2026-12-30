"""Images, samplers and texel buffers for the SPIR-V compute modules the harness runs on Vulkan.

A Vulkan compute shader reads an opaque resource through a ``UniformConstant`` variable decorated with
``DescriptorSet`` and ``Binding`` (Vulkan 1.3 specification, section 15.6.1, "Shader Resource and Descriptor Type
Correspondence"). An ``OpTypeImage`` whose ``Sampled`` operand is 1 is a sampled image, or a uniform texel buffer when
its ``Dim`` is ``Buffer``; one whose ``Sampled`` operand is 2 is a storage image, or a storage texel buffer. An
``OpTypeSampler`` is a sampler and an ``OpTypeSampledImage`` a combined image sampler. An ``OpTypeArray`` of any of
them is that many descriptors at one binding, and an ``OpTypeRuntimeArray`` :data:`RUNTIME_COUNT` of them, a count
the host chooses. :func:`declarations` reads every such variable and :func:`manifest` writes the file that tells
``vkrun`` what to create and bind.

The textures have the shapes and texels of :mod:`.glsl_resources`. Sampled images and combined image samplers count
as its samplers and storage images and storage texel buffers as its images, uniform texel buffers as its samplers,
each family in (set, binding) order and counting array elements, so a native probe and its translation read the same
texels when they declare the same resources in the same order, whatever bindings they use. A sampled image has the
four-component 32-bit format of its sampled type, and a storage image the format its ``Format`` operand names, or that
of its sampled type when the operand is ``Unknown``. Every sampler filters to the nearest texel of the nearest level and
repeats its coordinates. For the single-store probes, :func:`after_store` gives the expected bytes of the entire
image or texel buffer. :func:`after_image_update` checks a read and write across one or two storage images.

An image a ``Dref`` instruction samples, and one whose ``Depth`` operand is 1, holds 32-bit float depths, and the
sampler such an instruction reads through passes when the reference is at most the texel. Vulkan has no buffer copy to
a multisampled image, so its samples are all zero. A multisampled storage image is
bound only to compare its sample count. The clear cannot distinguish texels or writes.

lavapipe is llvmpipe's Vulkan driver, so a module that takes a texel pointer for an image atomic runs ``ordered``,
with ``LP_NUM_THREADS=0``, which runs its workgroups one after another in index order.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

from . import glsl_resources
from .interface import InterfaceChanged

# The descriptors the host binds for a runtime array: enough for every probe's index, which reads one of two.
RUNTIME_COUNT = 4

# VkDescriptorType (Vulkan 1.3, section 14.2.2).
SAMPLER, COMBINED, SAMPLED, STORAGE_IMAGE, UNIFORM_TEXEL, STORAGE_TEXEL = range(6)
# The family whose ordinals a descriptor type counts in, as :mod:`.glsl_resources` counts samplers and images.
_FAMILY = {
    COMBINED: "sampler",
    SAMPLED: "sampler",
    UNIFORM_TEXEL: "sampler",
    STORAGE_IMAGE: "image",
    STORAGE_TEXEL: "image",
}
_TYPE_NAMES = {
    SAMPLER: "sampler",
    COMBINED: "combined image sampler",
    SAMPLED: "sampled image",
    STORAGE_IMAGE: "storage image",
    UNIFORM_TEXEL: "uniform texel buffer",
    STORAGE_TEXEL: "storage texel buffer",
}

# SPIR-V Image Format operand -> :mod:`.glsl_resources` format name.
_SPIRV_FORMATS = {
    "Rgba32f": "rgba32f",
    "Rgba16f": "rgba16f",
    "Rg32f": "rg32f",
    "Rg16f": "rg16f",
    "R32f": "r32f",
    "R16f": "r16f",
    "Rgba8": "rgba8",
    "Rgba16": "rgba16",
    "Rg8": "rg8",
    "R8": "r8",
    "R16": "r16",
    "Rgba8Snorm": "rgba8_snorm",
    "Rgba32i": "rgba32i",
    "Rgba16i": "rgba16i",
    "Rgba8i": "rgba8i",
    "Rg32i": "rg32i",
    "R32i": "r32i",
    "Rgba32ui": "rgba32ui",
    "Rgba16ui": "rgba16ui",
    "Rgba8ui": "rgba8ui",
    "Rg32ui": "rg32ui",
    "R32ui": "r32ui",
}
# Format name -> (VkFormat, struct code of one component, scale of a normalized component or None).
_VULKAN_FORMATS = {
    "rgba32f": (109, "f", None),
    "rgba16f": (97, "e", None),
    "rg32f": (103, "f", None),
    "rg16f": (83, "e", None),
    "r32f": (100, "f", None),
    "r16f": (76, "e", None),
    "rgba8": (37, "B", 255),
    "rgba16": (91, "H", 65535),
    "rg8": (16, "B", 255),
    "r8": (9, "B", 255),
    "r16": (70, "H", 65535),
    "rgba8_snorm": (38, "b", 127),
    "rgba32i": (108, "i", None),
    "rgba16i": (96, "h", None),
    "rgba8i": (42, "b", None),
    "rg32i": (102, "i", None),
    "r32i": (99, "i", None),
    "rgba32ui": (107, "I", None),
    "rgba16ui": (95, "H", None),
    "rgba8ui": (41, "B", None),
    "rg32ui": (101, "I", None),
    "r32ui": (98, "I", None),
    glsl_resources.DEPTH: (126, "f", None),
}
# Dimension -> (VkImageType, VkImageViewType, extent, array layers), with the extents of :mod:`.glsl_resources`.
_WIDE, _SIDE, _LAYERS, _FACES = 64, 4, 2, 6
_SHAPES = {
    "1D": (0, 0, (_WIDE, 1, 1), 1),
    "1DArray": (0, 4, (_WIDE, 1, 1), _LAYERS),
    "2D": (1, 1, (_SIDE, _SIDE, 1), 1),
    "2DArray": (1, 5, (_SIDE, _SIDE, 1), _LAYERS),
    "3D": (2, 2, (_SIDE, _SIDE, _SIDE), 1),
    "Cube": (1, 3, (_SIDE, _SIDE, 1), _FACES),
    "CubeArray": (1, 6, (_SIDE, _SIDE, 1), _FACES * _LAYERS),
    "Buffer": (0, 0, (_WIDE, 1, 1), 1),
    "2DMS": (1, 1, (_SIDE, _SIDE, 1), 1),
    "2DMSArray": (1, 5, (_SIDE, _SIDE, 1), _LAYERS),
}
_ELEMENTS = {
    "OpTypeFloat 32": "float",
    "OpTypeInt 32 1": "int",
    "OpTypeInt 32 0": "uint",
}

_DEFINITION = re.compile(r"^\s*(%\S+)\s*=\s*(Op\w+)\b([^\n]*)$", re.M)
_DECORATION = re.compile(
    r"^\s*OpDecorate\s+(%\S+)\s+(DescriptorSet|Binding)\s+(\d+)\s*$", re.M
)


def _definitions(text):
    return {
        name: (opcode, operands.split())
        for name, opcode, operands in _DEFINITION.findall(text)
    }


def _decorations(text):
    found = {}
    for name, kind, value in _DECORATION.findall(text):
        found.setdefault(name, {})[kind] = int(value)
    return found


def _image(name, operands, defined):
    """The descriptor type, dimension, element and format of the ``OpTypeImage`` with ``operands``."""
    if len(operands) < 7:
        raise InterfaceChanged(f"Malformed SPIR-V image type {name}")
    sampled_type, dim, depth, arrayed, multisampled, sampled, image_format = operands[
        :7
    ]
    opcode, rest = defined.get(sampled_type, ("", []))
    element = _ELEMENTS.get(" ".join([opcode, *rest]))
    if element is None:
        raise InterfaceChanged(
            f"The Vulkan harness creates no image of {sampled_type} ({name})"
        )
    if dim not in {"1D", "2D", "3D", "Cube", "Buffer"}:
        raise InterfaceChanged(f"The Vulkan harness creates no {dim} image ({name})")
    if sampled not in {"1", "2"}:
        raise InterfaceChanged(
            f"The SPIR-V image {name} is neither sampled nor storage"
        )
    dimension = (
        dim
        + ("MS" if multisampled == "1" else "")
        + ("Array" if arrayed == "1" else "")
    )
    if dimension not in _SHAPES:
        raise InterfaceChanged(
            f"The Vulkan harness creates no {dimension} image ({name})"
        )
    if image_format == "Unknown":
        format_name = glsl_resources._SAMPLED[element]
    elif image_format in _SPIRV_FORMATS:
        format_name = _SPIRV_FORMATS[image_format]
    else:
        raise InterfaceChanged(
            f"The Vulkan harness creates no {image_format} image ({name})"
        )
    stored = glsl_resources._FORMATS[format_name][2]
    if {"unorm": "float", "snorm": "float"}.get(stored, stored) != element:
        raise InterfaceChanged(
            f"The SPIR-V image {name} reads {element} from {image_format}"
        )
    if dim == "Buffer":
        kind = UNIFORM_TEXEL if sampled == "1" else STORAGE_TEXEL
    else:
        kind = SAMPLED if sampled == "1" else STORAGE_IMAGE
    if depth == "1" and element == "float" and kind == SAMPLED:
        format_name = _depth(dimension, format_name)
    record = {
        "type": kind,
        "dimension": dimension,
        "element": element,
        "format": format_name,
    }
    if kind == STORAGE_IMAGE and image_format == "Unknown":
        # This is a harness default, not a format required by the module.
        record["implicit_format"] = True
    return record


def _depth(dimension, format_name):
    """The format of a sampled image of ``dimension`` that holds depths. A multisampled one is only fetched from."""
    return format_name if "MS" in dimension else glsl_resources.DEPTH


def _compared(defined):
    """The variables of the images and samplers that the ``Dref`` instructions of a module compare through."""
    found, reached = set(), [
        operands[1] for opcode, operands in defined.values() if "Dref" in opcode
    ]
    while reached:
        name = reached.pop()
        opcode, operands = defined.get(name, ("", []))
        if opcode == "OpVariable":
            found.add(name)
        elif opcode == "OpSampledImage":
            reached += operands[1:3]
        elif opcode in {
            "OpLoad",
            "OpAccessChain",
            "OpInBoundsAccessChain",
            "OpCopyObject",
        }:
            reached.append(operands[1])
        else:
            raise InterfaceChanged(
                f"The Vulkan harness cannot tell which sampler {name} compares through"
            )
    return found


def _descriptor(name, pointee, defined):
    """The descriptor record of a ``UniformConstant`` variable whose pointee is ``pointee``."""
    count, opcode, operands = 1, *defined.get(pointee, ("", []))
    if opcode in {"OpTypeArray", "OpTypeRuntimeArray"}:
        if opcode == "OpTypeArray":
            length = defined.get(operands[1], ("", []))
            if length[0] != "OpConstant" or len(length[1]) < 2:
                raise InterfaceChanged(
                    f"The SPIR-V descriptor array {name} has no constant length"
                )
            count = int(length[1][1], 0)
        else:
            count = RUNTIME_COUNT
        opcode, operands = defined.get(operands[0], ("", []))
    if opcode == "OpTypeSampler":
        return {"type": SAMPLER, "count": count}
    if opcode == "OpTypeSampledImage":
        image_opcode, image_operands = defined.get(operands[0], ("", []))
        if image_opcode != "OpTypeImage":
            raise InterfaceChanged(f"The SPIR-V sampled image {name} has no image type")
        record = _image(name, image_operands, defined)
        if record["type"] == STORAGE_IMAGE or record["type"] == STORAGE_TEXEL:
            raise InterfaceChanged(f"The SPIR-V sampled image {name} is a storage one")
        # glslang writes GLSL's samplerBuffer, which has no sampler, as a sampled image of a texel buffer.
        kind = COMBINED if record["type"] == SAMPLED else UNIFORM_TEXEL
        return dict(record, type=kind, count=count)
    if opcode == "OpTypeImage":
        return dict(_image(name, operands, defined), count=count)
    raise InterfaceChanged(f"The Vulkan harness binds no {opcode or pointee} ({name})")


def buffer_bindings(text: str) -> dict[tuple[int, int], str]:
    """Map each distinct (descriptor set, binding) to the buffer mode vkrun needs."""
    defined, decorated = _definitions(text), _decorations(text)
    storage = set(re.findall(r"OpDecorate\s+(%\S+)\s+BufferBlock\b", text))
    result = {}
    for name, (opcode, operands) in defined.items():
        if opcode != "OpVariable" or operands[1:2] not in (
            ["Uniform"],
            ["StorageBuffer"],
        ):
            continue
        decoration = decorated.get(name, {})
        if set(decoration) != {"DescriptorSet", "Binding"}:
            raise InterfaceChanged(
                f"The SPIR-V buffer {name} has no descriptor set and binding"
            )
        slot = decoration["DescriptorSet"], decoration["Binding"]
        pointer, words = defined.get(operands[0], ("", []))
        if pointer != "OpTypePointer" or len(words) != 2:
            raise InterfaceChanged(f"The SPIR-V buffer {name} has no pointer type")
        # Before SPIR-V 1.3 a storage buffer is Uniform with a BufferBlock decoration.
        # For a descriptor array the decoration belongs to its element, not the array.
        block = words[1]
        kind, element = defined.get(block, ("", []))
        if kind in {"OpTypeArray", "OpTypeRuntimeArray"}:
            if not element:
                raise InterfaceChanged(
                    f"The SPIR-V buffer array {name} has no element type"
                )
            block = element[0]
        uniform = operands[1] == "Uniform" and block not in storage
        # Slang can give a ByteAddressBuffer several typed storage views, all
        # referring to the same binding. A single descriptor backs every view.
        mode = "uniform" if uniform else "inout"
        if result.setdefault(slot, mode) != mode:
            raise InterfaceChanged(f"Incompatible SPIR-V buffers use descriptor {slot}")
    return result


def declarations(text: str) -> list[dict]:
    """The descriptor records of the ``UniformConstant`` variables of the SPIR-V assembly ``text``.

    Each has ``name``, ``set``, ``binding``, ``type`` (a VkDescriptorType), ``count`` and, but for a sampler,
    ``dimension``, ``element``, ``format`` and ``ordinal``: the descriptors of its family before it in (set, binding)
    order. One that a ``Dref`` instruction reads through ``compares``. Raises :class:`InterfaceChanged` for one the harness cannot create or that has no set or binding.
    """
    defined, decorated = _definitions(text), _decorations(text)
    compared, records = _compared(defined), []
    multisampled_storage = None
    for name, (opcode, operands) in defined.items():
        if opcode != "OpVariable" or operands[1:2] != ["UniformConstant"]:
            continue
        pointer = defined.get(operands[0], ("", []))
        if pointer[0] != "OpTypePointer":
            raise InterfaceChanged(f"The SPIR-V variable {name} has no pointer type")
        decoration = decorated.get(name, {})
        if set(decoration) != {"DescriptorSet", "Binding"}:
            raise InterfaceChanged(
                f"The SPIR-V resource {name} has no descriptor set and binding"
            )
        record = _descriptor(name, pointer[1][1], defined)
        if record["type"] == STORAGE_IMAGE and "MS" in record["dimension"]:
            multisampled_storage = name
        if name in compared:
            record["compares"] = True
            if "format" in record:
                record["format"] = _depth(record["dimension"], record["format"])
        records.append(
            dict(
                record,
                name=name,
                set=decoration["DescriptorSet"],
                binding=decoration["Binding"],
            )
        )
    if multisampled_storage:
        # OpImageWrite has no result identifier, so looking only in the definitions
        # would miss it. Reject mixed use even if another image could be the writer.
        operations = re.findall(r"^\s*(?:%\S+\s*=\s*)?(OpImage\w*)\b", text, re.M)
        if set(operations) != {"OpImageQuerySamples"}:
            raise InterfaceChanged(
                f"The Vulkan harness only queries the sample count of a multisampled storage image ({multisampled_storage})"
            )
    records.sort(key=lambda record: (record["set"], record["binding"]))
    ordinals = {"sampler": 0, "image": 0}
    for record in records:
        family = _FAMILY.get(record["type"])
        if family:
            record["ordinal"] = ordinals[family]
            ordinals[family] += record["count"]
    return records


def bind_texture_rows(
    records: list[dict], source: str, *, target: str = "wgsl"
) -> None:
    """Give a widened texture the width and texels of the source image.

    GLSL ES represents all 1D images as a single row. WGSL does this for 1D arrays and depth textures only.
    Match by the ordinal that determines the texels, since a translation can change descriptor bindings.
    Keep the translated image and view types.
    """

    def key(record):
        return (
            _FAMILY[record["type"]],
            record["ordinal"],
            record["format"],
            record["count"],
        )

    rows = {
        key(record): record["dimension"]
        for record in declarations(source)
        if record.get("dimension") == "1DArray"
        or (
            record.get("dimension") == "1D"
            and (target == "gles" or record["format"] == glsl_resources.DEPTH)
        )
    }
    for record in records:
        if record.get("dimension") in ("2D", "2DArray"):
            original = rows.get(key(record))
            if original and record["dimension"] == original.replace("1D", "2D"):
                record["texel_dimension"] = original


def ordered(text: str) -> bool:
    """Whether the SPIR-V assembly ``text`` takes a texel pointer, which only an image atomic uses."""
    return re.search(r"\bOpImageTexelPointer\b", text) is not None


def element_bytes(record: dict, ordinal: int) -> bytes:
    """The bytes ``vkrun`` copies into the image or texel buffer of ``record`` for the resource of ``ordinal``, one
    level after another."""
    if record["type"] in {UNIFORM_TEXEL, STORAGE_TEXEL}:
        try:
            return glsl_resources.buffer_texels(record, ordinal)
        except RuntimeError as error:
            raise InterfaceChanged(str(error).replace("GLSL", "Vulkan")) from None
    _, components, kind = glsl_resources._FORMATS[record["format"]]
    source = {"int": "i", "uint": "I"}.get(kind, "f")
    _, code, scale = _VULKAN_FORMATS[record["format"]]
    stored = b""
    for level in range(_levels(record)):
        data = glsl_resources.texels(record, ordinal, level)
        values = struct.unpack(f"<{len(data) // 4}{source}", data)
        if kind != "depth":
            values = [v for index, v in enumerate(values) if index % 4 < components]
        if scale is not None:
            values = [round(value * scale) for value in values]
        stored += struct.pack(f"<{len(values)}{code}", *values)
    return stored


def _levels(record: dict) -> int:
    return glsl_resources.levels(record["dimension"], record["type"] == STORAGE_IMAGE)


def storage_from_glsl(records: list[dict]) -> list[dict]:
    """Use the same packed texels as Vulkan for the corresponding OpenGL image.

    Both harnesses generate the same initial texels. OpenGL uploads four components
    and converts to the internal format, which :func:`element_bytes` packs directly.
    """
    if len(records) != 1 or records[0]["kind"] != "image":
        raise InterfaceChanged("Expected one OpenGL storage image or buffer texture")
    record = records[0]
    kind = STORAGE_TEXEL if record["dimension"] == "Buffer" else STORAGE_IMAGE
    return [dict(record, type=kind)]


class StorageFormatChanged(InterfaceChanged):
    """The one expected storage image explicitly requires a different pixel format."""


def after_store(
    records: list[dict],
    dimension: str,
    image_format: str,
    layer: int,
    texel: bytes,
    *,
    positions: tuple[tuple[int, int], ...] = (),
) -> bytes:
    """The complete resource after the expected stores, preserving every other texel."""
    expected = STORAGE_TEXEL if dimension == "Buffer" else STORAGE_IMAGE
    if len(records) != 1:
        raise InterfaceChanged(f"Expected one storage resource, found {len(records)}")
    record = records[0]
    same_image = (
        record["type"] == expected
        and record["count"] == 1
        and record["dimension"] == dimension
    )
    if not same_image or record.get("format") != image_format:
        error = InterfaceChanged
        if (
            same_image
            and expected == STORAGE_IMAGE
            and record.get("format") in _VULKAN_FORMATS
            and not record.get("implicit_format")
        ):
            error = StorageFormatChanged
        raise error(
            f"Expected one {dimension} {image_format} {_TYPE_NAMES[expected]}, "
            f"found {record['count']} {record.get('dimension', '')} {record.get('format', '')} {_TYPE_NAMES[record['type']]}"
        )
    _, _, (width, height, depth), layers = _SHAPES[dimension]
    initial = element_bytes(record, record["ordinal"])
    if positions:
        if (
            (dimension, image_format, layer) != ("2D", "rgba32f", 0)
            or len(initial) != width * height * 16
            or len(texel) != len(positions) * 16
            or len(set(positions)) != len(positions)
            or any(not (0 <= x < width and 0 <= y < height) for x, y in positions)
        ):
            raise ValueError("Expected one RGBA32F texel per distinct in-bounds pixel")
        image = bytearray(initial)
        for lane, (x, y) in enumerate(positions):
            start = 16 * (y * width + x)
            image[start : start + 16] = texel[16 * lane : 16 * (lane + 1)]
        return bytes(image)
    stride = width * height * depth * len(texel)
    if not 0 <= layer < layers or stride * layers != len(initial):
        raise ValueError("The expected store does not fit the resource")
    offset = layer * stride
    return initial[:offset] + texel + initial[offset + len(texel) :]


def after_image_update(records: list[dict], count: int, increment: float) -> bytes:
    """Read image zero and update the last image, leaving all other texels as guards."""
    if count not in (1, 2):
        raise ValueError("Expected an in-place update or a pair of images")
    if len(records) != 1:
        raise InterfaceChanged(f"Expected one storage binding, found {len(records)}")
    record = records[0]
    # Slang leaves the view format to the host for RWTexture2D<float>.
    # Bind the probe's scalar view only when the module declares no format.
    implicit_float = record.get("implicit_format") and record.get("element") == "float"
    if (
        record["type"] != STORAGE_IMAGE
        or record["count"] != count
        or record["dimension"] != "2D"
        or (record["format"] != "r32f" and not implicit_float)
    ):
        raise InterfaceChanged(
            f"Expected one 2D r32f storage binding with descriptor count {count}"
        )
    if implicit_float:
        record["format"] = "r32f"
    images = [element_bytes(record, record["ordinal"] + i) for i in range(count)]
    (first,) = struct.unpack_from("<f", images[0])
    images[-1] = struct.pack("<f", first + increment) + images[-1][4:]
    return b"".join(images)


def seed_sampled_images(records: list[dict], seed: int) -> None:
    """Select another deterministic payload for each sampled image, retaining every slot and ordinal."""
    # Combined samplers and uniform texel buffers use the same read-only
    # payload ordinals as separate textures. Never seed a writable resource.
    images = [
        record
        for record in records
        if record["type"] in {SAMPLED, COMBINED, UNIFORM_TEXEL}
    ]
    if (
        type(seed) is not int
        or seed < 0
        or not images
        or any("MS" in r["dimension"] for r in images)
    ):
        raise InterfaceChanged(
            "Expected a nonnegative seed and single-sample image descriptors"
        )
    for image in images:
        image["texel_seed"] = seed


def manifest(records: list[dict], directory: Path) -> Path:
    """Write the data of every record and the manifest ``vkrun`` reads them from; return the manifest's path.

    One line per record: set, binding, descriptor type, descriptor count, VkFormat, VkImageType, VkImageViewType,
    width, height, depth, array layers, levels, samples, whether its sampler compares, and the name, in
    ``directory``, of the file holding every descriptor's data, one after another (``-`` for a sampler and a
    multisampled image, which have none).
    """
    lines = []
    for index, record in enumerate(records):
        fields = [record["set"], record["binding"], record["type"], record["count"]]
        compares = int(record.get("compares", False))
        if record["type"] == SAMPLER:
            lines.append(
                " ".join(map(str, [*fields, 0, 0, 0, 1, 1, 1, 1, 1, 1, compares, "-"]))
            )
            continue
        image_type, view_type, extent, layers = _SHAPES[record["dimension"]]
        if "texel_dimension" in record:
            record = dict(record, dimension=record["texel_dimension"])
            extent = _SHAPES[record["dimension"]][2]
        multisampled = "MS" in record["dimension"]
        path = directory / f"resource{index}.bin"
        if not multisampled:
            first = record["ordinal"] + record.get("texel_seed", 0)
            path.write_bytes(
                b"".join(
                    element_bytes(record, first + element)
                    for element in range(record["count"])
                )
            )
        vk_format = _VULKAN_FORMATS[record["format"]][0]
        lines.append(
            " ".join(
                map(
                    str,
                    [
                        *fields,
                        vk_format,
                        image_type,
                        view_type,
                        *extent,
                        layers,
                        _levels(record),
                        glsl_resources._SAMPLES if multisampled else 1,
                        compares,
                        "-" if multisampled else path.name,
                    ],
                )
            )
        )
    path = directory / "resources.txt"
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


def describe(record: dict) -> str:
    """A short human-readable name of the descriptor ``record``, for diagnostics."""
    return f"{_TYPE_NAMES[record['type']]} {record['name']} (set {record['set']}, binding {record['binding']})"
