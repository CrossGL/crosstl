"""Host expectations for storage resource templates."""

from __future__ import annotations

import struct

from .model import VOID, Feature, Param, Signature, Type

_IMAGE_STORES = {
    ("glsl", "imageStore"): "image2D",
    ("gles", "imageStore"): "image2D",
    ("wgsl", "textureStore"): "texture_storage_2d<F, W>",
}


def image_store(feature: Feature) -> bool:
    """The direct GLSL and WGSL function probes, including ES sources on Vulkan."""
    return (
        feature.category == "function"
        and (feature.language, feature.name) in _IMAGE_STORES
    )


def seed_image_store(feature: Feature, names, data):
    """Give each invocation a different in-bounds pixel and four distinguishable components."""
    import numpy as np

    image = Type.other(_IMAGE_STORES[feature.language, feature.name])
    if (
        feature.stage != "compute"
        or feature.signature != Signature(
            VOID, (Param(image), Param(Type("int", (2,))), Param(Type("float", (4,))))
        )
        or names != ("fin", "iin")
        or len(data) != 2
        or data[0].dtype != np.float32
        or data[1].dtype != np.int32
        or data[0].ndim != 1
        or data[0].size < 7
        or data[1].shape != data[0].shape
    ):
        return None
    # The probes read overlapping windows at i. No coordinate is on the
    # diagonal and swapping x and y writes four untouched pixels instead.
    coordinates = (1, 2, 3, 0, 1)
    colors = (9.25, -12.5, 15.75, -18.875, 21.5, -24.25, 27.75)
    data[0][: len(colors)] = colors
    data[1][: len(coordinates)] = coordinates
    positions = tuple(zip(coordinates, coordinates[1:]))
    texels = b"".join(
        struct.pack("<4f", *colors[i : i + 4]) for i in range(len(positions))
    )
    return ("2D", "rgba32f", 0, texels), positions


# Each template writes texel zero. An array writes layer one. Distinct
# inputs avoid both the initial value and an out-of-range uint conversion.
_FORMATS = {
    "storage-image": ("2D", "rgba32f"),
    "storage-image-1d": ("1D", "rgba32f"),
    "storage-image-3d": ("3D", "rgba32f"),
    "storage-image-array": ("2DArray", "rgba32f"),
    "storage-texel-buffer": ("Buffer", "rgba32f"),
    "unorm-storage-image": ("2D", "rgba8"),
    "integer-storage-image": ("2D", "r32ui"),
}


def surface_format(feature: Feature) -> str:
    """The CUDA and HIP normalized probes quantize before a raw uchar4 store."""
    if (
        feature.category == "resource"
        and feature.name == "unorm-storage-image"
        and feature.language in ("cuda", "hip")
    ):
        return "rgba8ui"
    return ""


def image_update(feature: Feature) -> tuple[int, float] | None:
    """The descriptor count and exact addend for a read followed by a store."""
    if feature.category != "resource":
        return None
    if feature.name == "read-write-image":
        return 1, 0.75
    if feature.name == "array-of-images":
        return 2, 0.75
    return None


def expected(feature: Feature) -> tuple[float, tuple[str, str, int, bytes]] | None:
    """Select a representable input and the exact bytes it must write."""
    return by_name(feature.name) if feature.category == "resource" else None


def by_name(name: str) -> tuple[float, tuple[str, str, int, bytes]] | None:
    """The corresponding expectation for a worker that receives the resource name."""
    if name not in _FORMATS:
        return None
    dimension, image_format = _FORMATS[name]
    if image_format == "rgba8":
        value = 83 / 255
        texel = bytes([83]) * 4
    elif image_format == "r32ui":
        value = 137.75
        texel = struct.pack("<I", 137)
    else:
        value = -2.25
        texel = struct.pack("<4f", value, value, value, value)
    return value, (dimension, image_format, int(dimension == "2DArray"), texel)
