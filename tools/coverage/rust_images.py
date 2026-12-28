"""Matched Rust and CrossGL storage layouts for rust-gpu's image operations."""

from __future__ import annotations

from .dialect import Dialect
from .model import VOID, Feature, Param, Signature, Type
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
    "Image::read": None,
    "Image::fetch": None,
    "Image::fetch_with_lod": _WORD,
    "Image::fetch_with(lod)": Type.other("SampleParams(integer lod)"),
    "Image::fetch_with(sample_index)": Type.other("SampleParams(sample_index)"),
}


def storage_write(feature: Feature) -> bool:
    """Whether the probe exchanges RGBA32F texels across a single workgroup."""
    if (
        feature.language != "rust"
        or feature.name != "Image::write"
        or feature.stage != "compute"
        or feature.group != "image"
    ):
        return False
    operands = (Param(_COORDINATES), Param(_TEXEL))
    image = Type.other("Image!(2D, format=rgba32f, sampled=false)")
    return feature.signature == Signature(
        VOID, (Param(image), *operands)
    ) and feature.counterpart == Signature(
        VOID, (Param(Type.other("image2D")), *operands)
    )


def _write(
    dialect: Dialect,
    name: str,
    baseline: bool,
    uniforms: Uniforms,
    image: Type,
) -> tuple[str, tuple[str, ...]]:
    """One writer per texel and a uniform image-memory barrier before the peer reads."""
    from .execution import THREADS

    rust = dialect.language == "rust"
    texture = uniforms.argument(image)
    rgba = dialect.construct(_TEXEL, [dialect.read("fin", j) for j in range(4)])
    body = [
        dialect.declare(_INT, "lane", dialect.cast(_INT, "i")),
        dialect.declare(_TEXEL, "rgba", rgba),
    ]
    # Write each of the 4x4 texels once. All invocations then read a
    # permutation of the tile using the same two offsets from the input.
    if not baseline:
        point = dialect.construct(_COORDINATES, ["lane & 3", "(lane / 4) & 3"])
        call = dialect.call(name, [texture, point, "rgba"])
        body += [
            "if i < 16 {" if rust else "if (i < 16u) {",
            "    " + dialect.statement(call),
            "}",
        ]
    barrier = (
        "all_memory_barrier_with_group_sync"
        if rust
        else "AllMemoryBarrierWithGroupSync"
    )
    body.append(dialect.statement(dialect.call(barrier, [])))
    peer = dialect.construct(
        _COORDINATES, ["(lane + iin[0]) & 3", "(lane / 4 + iin[1]) & 3"]
    )
    load = dialect.call(".read" if rust else "imageLoad", [texture, peer])
    body.append(dialect.store(load + " + rgba" if baseline else load))
    buffers = [
        (dialect.type(kind), key)
        for kind, key in ((Type("float"), "fin"), (_INT, "iin"), (_TEXEL, "outp"))
    ]
    source = dialect.kernel(
        buffers, body, declarations=uniforms.declarations, lanes=THREADS
    )
    return source, ("int", "int", *("float",) * 4, f"-> {_TEXEL!r}")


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
    storage = feature.name == "Image::read"
    counterpart_tail = (
        (coordinate,)
        if storage
        else (coordinate, Param(_INT, "in" if extra else "const"))
    )
    if (
        native.result != _TEXEL
        or counterpart.result != _TEXEL
        or native.params[1:] != tail
        or counterpart.params[1:] != counterpart_tail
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
    elif not rust and not storage:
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
    write = storage_write(feature)
    native, counterpart = feature.signature, feature.counterpart
    if (
        (output is None and feature.name not in _FETCHES and not write)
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
    if write:
        return _write(dialect, name, baseline, uniforms, image)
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
