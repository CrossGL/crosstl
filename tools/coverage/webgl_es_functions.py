"""Check the seven exact ES fragment overloads whose original output is constant."""

from __future__ import annotations

from . import webgl_pairs, webgl_textures, webgl_vectors

NAMES = frozenset(
    {
        "dFdx",
        "dFdy",
        "fwidth",
        "texture",
        "textureOffset",
        "textureProj",
        "textureProjOffset",
    }
)
_BLANK = "color = vec4(0.0);"


def expected(name, role):
    """Check each original output, projection and its optional second input."""
    if name not in NAMES:
        return None
    if role == "original":
        return [0.0] * 64
    if name in webgl_vectors.DERIVATIVES:
        if role in {"projected", "gradient"}:
            return webgl_vectors.derivative_pixels(name, uniform=role == "projected")
    elif role == "projected" or role == "offset" and name.endswith("Offset"):
        return webgl_textures.cases(name, shifted=role == "offset")[1]
    return None


def supported(feature):
    return (
        feature.language == "gles"
        and feature.name in NAMES
        and webgl_pairs._function(feature, "fragment")
    )


def _original(name, source, target):
    """Require the original operation on both sides, even for a zero derivative.

    These signatures have a single std140 float array and optionally one
    sampler. Check all statements, including the coordinates, before drawing.
    Do not use these patterns to recreate or edit the translation.
    """
    derivative = name in webgl_vectors.DERIVATIVES
    shape = "vec3" if derivative else "vec4"
    size = 3 if derivative or "Proj" in name else 2
    argument = "a0" if derivative else "a1"
    offset = ", ivec2(0, 0)" if name.endswith("Offset") else ""
    args = "a0" if derivative else f"u0, a1{offset}"
    precision = "precision highp float;\nprecision highp int;\n"
    if not derivative:
        precision += "precision highp sampler2D;\n"
    native = "#version 320 es\n" + precision
    native += "layout(std140, binding = 0) uniform B0 { float fin[32]; };\n"
    other = "#version 300 es\n" + precision
    if not derivative:
        native += "layout(binding = 8) uniform highp sampler2D u0;\n"
        other += "uniform highp sampler2D u0;\n"
    native += "layout(location = 0) out vec4 color;\nvoid main() {\n"
    other += """// Constant Buffers
layout(std140) uniform B0 {
    float fin[32];
};
// Fragment Shader
layout(location = 0) out vec4 fragColor;
void main() {
    vec4 color;
"""
    for actual, header, expr, tail in (
        (source, native, "fin[i + {}u]", "}\n"),
        (target, other, "fin[(i + {}u)]", "    fragColor = color;\n    return;\n}\n\n"),
    ):
        components = ", ".join(expr.format(i) for i in range(size))
        if actual != header + f"""    uint i = 0u;
    {shape} outp[1];
    vec{size} {argument} = vec{size}({components});
    {shape} r = {name}({args});
    outp[i] = r;
    {_BLANK}
""" + tail:
            return False
    return True


def projected(name, original):
    color = "vec4(outp[0], a0.x)" if name in webgl_vectors.DERIVATIVES else "outp[0]"
    return original.replace(_BLANK, f"color = {color};")


def companion(feature, visible, *, translated=False):
    kind = webgl_pairs.companion_kind(feature)
    if kind == "gradient":
        arg = (
            "((a0 * gl_FragCoord.x) + ((a0.yzx * vec3((-2.0), 0.5, 4.0)) * gl_FragCoord.y))"
            if translated
            else webgl_vectors.gradient("a0")
        )
        return visible.replace(f"{feature.name}(a0)", f"{feature.name}({arg})")
    if kind == "offset":
        return visible.replace(
            "ivec2(0, 0)", "ivec2(1, (-1))" if translated else "ivec2(1, -1)"
        )
    return ""


def verified(row):
    """The visible pair may replace only the final constant color assignment."""
    feature = row.feature
    if not (
        supported(feature)
        and len(row.sources) == 2
        and _original(feature.name, *row.sources)
    ):
        return False
    if row.projected_colors != tuple(
        projected(feature.name, source) for source in row.sources
    ):
        return False
    if not webgl_pairs.companion_kind(feature):
        return not row.companion_sources
    native, translated = row.projected_colors
    return row.companion_sources == (
        companion(feature, native),
        companion(feature, translated, translated=True),
    )
