"""Bounded reads of OpenCL image metadata on two distinct device images."""

from __future__ import annotations

import re

from .model import DIRECTIONS, Param, Signature, Type

MISMATCH = "native image query differs from the host descriptor"
UNAVAILABLE = "cannot verify two distinct OpenCL image descriptors"

# Match the selected overload and its CrossGL counterpart. Mip counts and
# multisampled images require optional device support outside this profile.
_IMAGES = {
    "get_image_width": ("image2d_t", "texture2D", "textureSize({0}, 0).x"),
    "get_image_height": ("image2d_t", "texture2D", "textureSize({0}, 0).y"),
    "get_image_depth": ("image3d_t", "texture3D", "textureSize({0}, 0).z"),
    "get_image_dim": ("image2d_t", "texture2D", "textureSize({0}, 0)"),
    "get_image_array_size": (
        "image1d_array_t",
        "texture1DArray",
        "uint64(textureSize({0}, 0).y)",
    ),
    "get_image_channel_order": ("image2d_t", "texture2D", "get_image_channel_order"),
    "get_image_channel_data_type": (
        "image2d_t",
        "texture2D",
        "get_image_channel_data_type",
    ),
}
# Only the declared image queries, scalar/vector casts, swizzles and pure
# values can appear in these expressions. In particular no texel is read.
_VALUE = re.compile(
    r"\b(?:u?int2?|ulong|i|r|a0|u0|"
    + "|".join(_IMAGES)
    + r")\b|\.[xyz]{1,3}\b|\b\d+u?\b|==|&&|[ (),^]"
)
_HIGH = re.compile(r"\br >> (?:32\b|\(\(ulong\)\(32\)\))")
_BODY = re.compile(
    r"    (int2?|ulong) r = ([^;\n]+);\n(?:    outp\[i\] = ([^;\n]+);\n)?[ \n]*"
)


def checked(name, group):
    return isinstance(name, str) and group == "image-read-and-write" and name in _IMAGES


def _layout(source, kernel, image, kind, native):
    entry = kernel.fullmatch(source)
    storage = "uint2" if kind == "ulong" else kind
    if not entry or not re.fullmatch(
        rf"__global {storage}\* outp, (?:__)?read_only {image} [au]0", entry[2]
    ):
        return False
    body = _BODY.fullmatch(entry[3])
    if not body or body[1] != kind or (native and body[3] is None):
        return False
    store = body[3] or ""
    if kind == "ulong":
        store = _HIGH.sub("r", store)
    return not _VALUE.sub("", body[2]) and not _VALUE.sub("", store)


def _profile(feature):
    if not checked(feature.name, feature.group):
        return None
    image, texture, spelling = _IMAGES[feature.name]
    if feature.name == "get_image_array_size":
        value, kind = Type("uint64"), "ulong"
    elif feature.name == "get_image_dim":
        value, kind = Type("int", (2,)), "int2"
    else:
        value, kind = Type("int"), "int"
    if (
        feature.language == "opencl"
        and feature.category == "function"
        and feature.stage == "compute"
        and not (feature.target or feature.extension or feature.spelling)
        and feature.crossgl == spelling
        and feature.signature == Signature(
            value, (Param(Type.other("read_only " + image)),)
        )
        and feature.counterpart == Signature(value, (Param(Type.other(texture)),))
    ):
        return image, kind
    return None


def keep_high_word(feature):
    return feature.name == "get_image_array_size" and _profile(feature) is not None


def accepts(result, kernel):
    profile = _profile(result.feature)
    if not profile:
        return False
    image, kind = profile
    return (
        result.direction in DIRECTIONS
        and not result.into
        and not result.reference
        and len(result.sources) == 2
        and _layout(result.sources[0], kernel, image, kind, True)
        and _layout(result.sources[1], kernel, image, kind, False)
    )


def prepare(queue, name, threads):
    """Check the descriptors before using the requested values as an independent oracle."""
    import numpy as np
    import pyopencl as cl

    if not queue.device.image_support:
        return None
    images, results = [], []
    array, volume = name == "get_image_array_size", name == "get_image_depth"
    for (w, h, z), order, channel in (
        ((7, 3, 2), cl.channel_order.R, cl.channel_type.SIGNED_INT32),
        ((4, 5, 6), cl.channel_order.RGBA, cl.channel_type.UNORM_INT8),
    ):
        fmt = cl.ImageFormat(order, channel)
        if array:
            # PyOpenCL can otherwise create a single-layer array for a 2-tuple.
            desc = cl.ImageDescriptor()
            desc.image_type = cl.mem_object_type.IMAGE1D_ARRAY
            desc.shape = (w, h)
            desc.array_size = h
            image = cl.Image(queue.context, cl.mem_flags.READ_ONLY, fmt, desc=desc)
        else:
            shape = (w, h, z) if volume else (w, h)
            image = cl.create_image(
                queue.context, cl.mem_flags.READ_ONLY, fmt, shape=shape
            )
        if (
            (image.width, image.height, image.depth, image.array_size)
            != (w, 0 if array else h, z if volume else 0, h if array else 0)
            or image.format.channel_order != order
            or image.format.channel_data_type != channel
        ):
            return None
        value = {
            "get_image_width": w,
            "get_image_height": h,
            "get_image_depth": z,
            "get_image_dim": (w, h),
            "get_image_array_size": (h, 0),
            "get_image_channel_order": order,
            "get_image_channel_data_type": channel,
        }[name]
        images.append(image)
        results.append(np.tile(np.asarray(value, np.uint32), threads))
    return images, np.concatenate(results)
