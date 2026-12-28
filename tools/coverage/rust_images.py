"""Matched Rust and CrossGL storage layouts for rust-gpu's image queries."""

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


def kernel(
    feature: Feature, dialect: Dialect, name: str, baseline: bool
) -> tuple[str, tuple[str, ...]] | None:
    """Rust returns unsigned values. The GLSL equivalents return nonnegative signed integers."""
    output = _QUERIES.get(feature.name)
    native, counterpart = feature.signature, feature.counterpart
    if (
        output is None
        or native is None
        or counterpart is None
        or dialect.language not in {"rust", "crossgl"}
    ):
        return None
    level = feature.name.endswith("_lod")
    if (
        native.result != output
        or counterpart.result != Type("int", output.shape)
        or not native.params
        or not counterpart.params
        or native.params[1:] != ((Param(_WORD),) if level else ())
        or counterpart.params[1:] != ((Param(Type("int")),) if level else ())
    ):
        return None
    rust = dialect.language == "rust"
    image = (native if rust else counterpart).params[0].type
    uniforms = Uniforms(dialect)
    if not uniforms.takes(image):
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
