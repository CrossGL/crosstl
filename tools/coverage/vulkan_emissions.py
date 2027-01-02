"""Supplement the direct geometry function checks with observable point and line draws."""

from .model import VOID, Feature, Param, Signature, Type


def _feature(language, name):
    spirv = language == "spirv"
    params = (Param(Type("int"), "const"),) if "Stream" in name else ()
    return Feature(
        language,
        "function",
        ("Op" if spirv else "") + name,
        Signature(VOID, params),
        group="core-primitive" if spirv else "geometry-shader-functions",
        crossgl=name,
        stage="geometry",
        spelling=name if spirv else "",
    )


FEATURES = {
    f.name: f
    for language in ("glsl", "spirv")
    for f in (
        _feature(language, "EmitVertex"),
        _feature(language, "EmitStreamVertex"),
        _feature(language, "EndPrimitive"),
        _feature(language, "EndStreamPrimitive"),
    )
}
STREAMS = frozenset(name for name in FEATURES if "Stream" in name)
LINES = frozenset(name for name in FEATURES if name.endswith("Primitive"))
