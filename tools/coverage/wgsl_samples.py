"""Direct fragment companions for WGSL 2D texture sampling on Dawn."""

from __future__ import annotations

import struct

from . import tint
from .model import DIRECTIONS, Feature, Param, Result, Signature, Type

LABEL = "texture sampling"
NOT_SELECTED = "the WebGPU texture draw was not selected"


def _probe(name):
    depth = name == "textureSampleCompare"
    result = Type("float", () if depth else (4,))
    uv = Param(Type("float", (2,)))
    extra = () if name == "textureSample" else (Param(Type("float")),)
    texture = Param(Type.other("texture_depth_2d" if depth else "texture_2d<f32>"))
    sampler = Param(Type.other("sampler_comparison" if depth else "sampler"))
    combined = Param(Type.other("sampler2DShadow" if depth else "sampler2D"))
    arguments = (Param(Type("float", (3,))),) if depth else (uv, *extra)
    return Feature(
        "wgsl",
        "function",
        name,
        Signature(result, (texture, sampler, uv, *extra)),
        group="textures",
        crossgl="texture",
        stage="fragment",
        counterpart=Signature(result, (combined, *arguments)),
    )


PROBES = {
    name: _probe(name)
    for name in ("textureSample", "textureSampleBias", "textureSampleCompare")
}


def supports(feature: Feature) -> bool:
    return feature == PROBES.get(feature.name)


def accepts(result: Result) -> bool:
    return (
        result.direction in DIRECTIONS
        and not (result.reference or result.into or result.partner_target)
        and supports(result.feature)
    )


def source(feature: Feature, *, crossgl=False) -> str:
    """The original storage probe has constant coordinates and all fragments write slot zero."""
    if not supports(feature):
        raise ValueError("not a direct WGSL sample")
    name = feature.name
    depth = name == "textureSampleCompare"
    bias = name == "textureSampleBias"
    if crossgl:
        sampler = "sampler2DShadow" if depth else "sampler2D"
        arguments = "vec3(input.uv, input.uv.x)" if depth else "input.uv"
        if bias:
            arguments += ", 2.0 * floor(input.uv.x * 2.0) - 1.0"
        result = f"texture(tex, {arguments})"
        if depth:
            result = f"vec4({result}, input.uv, 1.0)"
        return f"""shader Probe {{
    struct FragmentInput {{ vec2 uv; }}
    struct FragmentOutput {{ vec4 color; }}
    fragment {{
        uniform {sampler} tex;
        FragmentOutput main(FragmentInput input) {{
            FragmentOutput output;
            output.color = {result};
            return output;
        }}
    }}
}}
"""
    texture = "texture_depth_2d" if depth else "texture_2d<f32>"
    sampler = "sampler_comparison" if depth else "sampler"
    arguments = ", uv.x" if depth else ""
    if bias:
        arguments = ", 2.0 * floor(uv.x * 2.0) - 1.0"
    result = f"{name}(tex, smp, uv{arguments})"
    if depth:
        result = f"vec4<f32>({result}, uv, 1.0)"
    return f"""@group(0) @binding(8) var tex: {texture};
@group(0) @binding(9) var smp: {sampler};
@fragment
fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {{
    return {result};
}}
"""


def _pixel(name, draw, x, y):
    if x not in range(4) or y not in range(4):
        return (-13.0, -7.0, -11.0, -9.0)
    u, v = (x + 0.625) / 4, (y + 0.75) / 4
    if name == "textureSampleCompare":
        # A less-equal comparison succeeds for an equal or greater stored depth.
        return (float((2 * x + y + draw) % 3 != 0), u, v, 1.0)
    # A 16 by 16 image viewed over four pixels selects mip two.
    level = 2
    if name == "textureSampleBias":
        level = 1 if x < 2 else 3
    size = 16 >> level
    offset = 4 * (size * int(v * size) + int(u * size))
    scale = (-1.0 if draw else 1.0) * 2 ** (level - 1)
    return tuple(scale * (1.0 + (offset + c) / 1024.0) for c in range(4))


def _difference(name, image):
    for draw in range(2):
        for y in range(6):
            for x in range(6):
                pixel = _pixel(name, draw, x - 1, y - 1)
                words = struct.unpack("<4I", struct.pack("<4f", *pixel))
                start = 4 * (36 * draw + 6 * y + x)
                for channel, expected in enumerate(words):
                    actual = image[start + channel]
                    if actual != expected:
                        return (
                            f"draw {draw + 1}, pixel ({x}, {y}), channel {channel}: "
                            f"expected 0x{expected:08x}, got 0x{actual:08x}"
                        )
    return ""


def compare(result: Result) -> tuple[bool | None, str]:
    """Require a complete, independently verified reference before judging the translation."""
    name = result.feature.name
    native, translated, reason = tint.sample_images(
        result.sources,
        output=result.direction == "output",
        depth=name == "textureSampleCompare",
    )
    if native is None:
        return None, reason
    if mismatch := _difference(name, native):
        return None, f"its native probe diverged from the expected output\n{mismatch}"
    if translated is None:
        return (
            False if reason.startswith("invalid WebGPU translation:") else None
        ), reason
    mismatch = _difference(name, translated)
    return not mismatch, mismatch
