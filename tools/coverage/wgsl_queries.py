"""Native WGSL references for the signed results of CrossGL texture queries."""

from __future__ import annotations

from .languages import DIALECTS
from .model import Feature, Param, Signature, Type
from .objects import Uniforms
from .probes import Probe

# Native sampled texture, combined CrossGL sampler, counterpart and result shape.
_QUERIES = {
    "textureDimensions": ("texture_2d<T>", "sampler2D", "textureSize", (2,)),
    "textureNumLayers": ("texture_2d_array<T>", "sampler2DArray", "textureSize", (3,)),
    "textureNumLevels": ("texture_2d<T>", "sampler2D", "textureQueryLevels", ()),
    "textureNumSamples": (
        "texture_multisampled_2d<T>",
        "sampler2DMS",
        "textureSamples",
        (),
    ),
}


def reference(feature: Feature) -> Probe | None:
    """Match the exact texture overload and storage layout used by the output row."""
    if (
        feature.language != "wgsl"
        or feature.category != "function"
        or feature.group != "textures"
        or feature.stage != "compute"
        or feature.name not in _QUERIES
    ):
        return None
    image, sampler, query, shape = _QUERIES[feature.name]
    layers = feature.name == "textureNumLayers"
    texture = Type.other(image)
    unsigned = Type("uint", () if layers else shape)
    output = Type("int", shape)
    params = (Param(Type.other(sampler)),)
    if query == "textureSize":
        params += (Param(Type("int"), "const"),)
    dialect = DIALECTS["wgsl"]
    uniforms = Uniforms(dialect)
    if (
        feature.signature != Signature(unsigned, (Param(texture),))
        or feature.crossgl != query
        or feature.counterpart != Signature(output, params)
        or not uniforms.takes(texture)
    ):
        return None

    # WGSL returns unsigned extents. textureDimensions without a level reads level zero.
    # For an array the signed CrossGL result also contains the number of layers in z.
    resource = uniforms.argument(texture)
    call = dialect.call(feature.name, [resource])
    if layers:
        dimensions = dialect.call("textureDimensions", [resource])
        call = dialect.construct(Type("uint", shape), [dimensions, call])
    source = dialect.kernel(
        [(dialect.scalar("float"), "fin"), (dialect.type(output), "outp")],
        [dialect.declare(output, "r", dialect.cast(output, call)), dialect.store("r")],
        declarations=uniforms.declarations,
    )
    return Probe("wgsl", source, dialect.entry, dialect.suffix, (f"-> {output!r}",))
