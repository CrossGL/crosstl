"""Check clip(float2) on a varying without racing the ordinary probe's outp[0]."""

from __future__ import annotations

from .model import VOID, Feature, Param, Signature, Type

LABEL = "clip"
_FEATURES = {
    language: Feature(
        language,
        "function",
        LABEL,
        Signature(VOID, (Param(Type("float", (2,))),)),
        group=group,
        crossgl=LABEL,
        stage="fragment",
    )
    for language, group in (("hlsl", "intrinsics"), ("slang", "hlsl"))
}


def supports(feature: Feature) -> bool:
    return feature == _FEATURES.get(feature.language)


def counterpart(language: str, name: str, target: str) -> str:
    if name == LABEL and language in _FEATURES and target in _FEATURES:
        return LABEL
    return ""


def source(feature: Feature, *, crossgl=False) -> str:
    """The cut passes exactly through pixel centers in column one and row two."""
    if not supports(feature):
        raise ValueError("expected the two-component fragment clip overload")
    if crossgl:
        return """shader Probe {
    struct FragmentInput { vec2 uv; }
    struct FragmentOutput { vec4 color; }
    fragment {
        FragmentOutput main(FragmentInput input) {
            FragmentOutput output;
            vec2 a = input.uv - vec2(0.375, 0.625);
            clip(a);
            output.color = vec4(input.uv, 0.0, 1.0);
            return output;
        }
    }
}
"""
    attribute = '[shader("fragment")]\n' if feature.language == "slang" else ""
    return attribute + """float4 main(float2 uv : TEXCOORD0) : SV_Target {
    float2 a = uv - float2(0.375, 0.625);
    clip(a);
    return float4(uv, 0.0, 1.0);
}
"""


def pixels():
    """Either negative component preserves both clears. Zero survives."""
    depths = []
    for y in range(4):
        for x in range(4):
            if x < 1 or y < 2:
                yield from (-11, -12, -13, -14)
                depths.append(1)
            else:
                yield from ((x + 0.5) / 4, (y + 0.5) / 4, 0, 1)
                depths.append(0.375)
    yield from depths
