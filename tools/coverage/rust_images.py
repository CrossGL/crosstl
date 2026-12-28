"""Matched Rust and CrossGL storage layouts for rust-gpu's image queries and texel fetches."""

from __future__ import annotations

from .dialect import Dialect
from .model import Feature, Param, Type
from .objects import Uniforms

_WORD = Type("uint")
_EXTENT = Type("uint", (2,))
_QUERIES = {
    "Image::query_levels": _WORD,
    "Image::query_samples": _WORD,
    "Image::query_size": _EXTENT,
    "Image::query_size_lod": _EXTENT,
    "SampledImage::query_size": _EXTENT,
    "SampledImage::query_size_lod": _EXTENT,
}


_INT = Type("int")
_COORDINATES = Type("int", (2,))
_TEXEL = Type("float", (4,))
_FETCHES = {
    "Image::fetch": None,
    "Image::fetch_with_lod": _WORD,
    "Image::fetch_with(lod)": Type.other("SampleParams(integer lod)"),
    "Image::fetch_with(sample_index)": Type.other("SampleParams(sample_index)"),
}


def _fetch(
    feature: Feature,
    dialect: Dialect,
    name: str,
    baseline: bool,
    uniforms: Uniforms,
    image: Type,
) -> tuple[str, tuple[str, ...]] | None:
    """Read the same bounded coordinates and sample or level from both probes."""
    native, counterpart = feature.signature, feature.counterpart
    extra = _FETCHES[feature.name]
    coordinate = Param(_COORDINATES)
    tail = (coordinate, Param(extra)) if extra else (coordinate,)
    if (
        native.result != _TEXEL
        or counterpart.result != _TEXEL
        or native.params[1:] != tail
        or counterpart.params[1:]
        != (coordinate, Param(_INT, "in" if extra else "const"))
    ):
        return None
    rust = dialect.language == "rust"
    # The fixture has 4x4 texels at level 0 and 2x2 at level 1. The
    # multisampled view has four samples at each of its 4x4 texels.
    mask = 1 if extra and feature.name != "Image::fetch_with(sample_index)" else 3
    xy = [f"{dialect.read('iin', axis)} & {mask}" for axis in range(2)]
    body = [dialect.declare(_COORDINATES, "a1", dialect.construct(_COORDINATES, xy))]
    arguments = [uniforms.argument(image), "a1"]
    components = ["a1.x", "a1.y"]
    if extra:
        index = f"{dialect.read('iin', 2)} & {mask}"
        kind = _WORD if rust and extra == _WORD else _INT
        body.append(
            dialect.declare(
                kind, "a2", dialect.cast(_WORD, index) if kind == _WORD else index
            )
        )
        operand = dialect.making(extra.opaque) if rust and extra.opaque else None
        arguments.append(operand[1].format("a2") if operand else "a2")
        components.append("a2")
    elif not rust:
        arguments.append("0")
    call = dialect.call(name, arguments)
    if baseline:
        parts = [dialect.cast(Type("float"), component) for component in components]
        call = dialect.construct(_TEXEL, parts + ["0.0"] * (4 - len(parts)))
    body.extend([dialect.declare(_TEXEL, "r", call), dialect.store("r")])
    buffers = [(dialect.type(_INT), "iin"), (dialect.type(_TEXEL), "outp")]
    source = dialect.kernel(buffers, body, declarations=uniforms.declarations)
    return source, ("int",) * len(components) + (f"-> {_TEXEL!r}",)


def kernel(
    feature: Feature, dialect: Dialect, name: str, baseline: bool
) -> tuple[str, tuple[str, ...]] | None:
    """Build only the matching image signatures whose operands and result can share the same buffers."""
    output = _QUERIES.get(feature.name)
    native, counterpart = feature.signature, feature.counterpart
    if (
        (output is None and feature.name not in _FETCHES)
        or native is None
        or counterpart is None
        or not native.params
        or not counterpart.params
        or dialect.language not in {"rust", "crossgl"}
    ):
        return None
    rust = dialect.language == "rust"
    image = (native if rust else counterpart).params[0].type
    uniforms = Uniforms(dialect)
    if not uniforms.takes(image):
        return None
    if feature.name in _FETCHES:
        return _fetch(feature, dialect, name, baseline, uniforms, image)

    # Rust returns unsigned dimensions. GLSL returns nonnegative signed integers.
    level = feature.name.endswith("_lod")
    if (
        native.result != output
        or counterpart.result != Type("int", output.shape)
        or native.params[1:] != ((Param(_WORD),) if level else ())
        or counterpart.params[1:] != ((Param(Type("int")),) if level else ())
    ):
        return None
    arguments = [uniforms.argument(image)]
    buffers = [(dialect.type(_WORD), "uin"), (dialect.type(output), "outp")]
    body = []
    word = dialect.read("uin", 0)
    if level:
        # Tests bind two mip levels. Both probes read the same unsigned LOD
        # before converting it to the parameter type of textureSize.
        body.append(dialect.declare(_WORD, "level", f"{word} & {dialect.one}"))
        arguments.append("level" if rust else dialect.cast(Type("int"), "level"))
        reference = dialect.construct(output, ["level", "level"])
    else:
        reference = dialect.constant(output)
    call = dialect.call(name, arguments)
    value = call if rust else dialect.cast(output, call)
    body.append(dialect.declare(output, "r", reference if baseline else value))
    stored = "r"
    if not level:
        # Without an explicit LOD the query alone would leave a dead buffer.
        mask = dialect.construct(output, [word, word]) if output.shape else word
        stored = f"r ^ {mask}"
    body.append(dialect.store(stored))
    source = dialect.kernel(buffers, body, declarations=uniforms.declarations)
    return source, ("uint", f"-> {output!r}")
