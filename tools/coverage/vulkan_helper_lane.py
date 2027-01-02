"""Observe Slang's IsHelperLane() call on a pair of one-pixel-wide strips."""

from __future__ import annotations

from .model import Feature, Signature, Type

LABEL = "IsHelperLane"
_FEATURE = Feature(
    "slang",
    "function",
    LABEL,
    Signature(Type("bool"), ()),
    group="hlsl",
    crossgl=LABEL,
    stage="fragment",
)


def supports(feature: Feature) -> bool:
    return feature == _FEATURE


def source(feature: Feature, *, crossgl=False) -> str:
    """Exercise the function spelling directly, including in CrossGL output probes."""
    if not supports(feature):
        raise ValueError("expected the Slang fragment helper query")
    if crossgl:
        return """shader Probe {
    struct FragmentInput { vec2 uv; }
    struct FragmentOutput { vec4 color; }
    fragment {
        FragmentOutput main(FragmentInput input) {
            FragmentOutput output;
            bool helper = IsHelperLane();
            float lane = helper ? 2.0 : -1.0;
            float weight = 1.0 - input.uv.y * input.uv.y;
            output.color = vec4(input.uv.x, lane, abs(dFdx(lane)) * weight, abs(dFdy(lane)) * weight);
            return output;
        }
    }
}
"""
    return """[shader("fragment")]
float4 main(float2 uv : TEXCOORD0) : SV_Target {
    bool helper = IsHelperLane();
    float lane = helper ? 2.0 : -1.0;
    float weight = 1.0 - uv.y * uv.y;
    return float4(uv.x, lane, abs(ddx(lane)) * weight, abs(ddy(lane)) * weight);
}
"""


def pixels():
    """Only the midpoint has covered neighbors on both sides along the strip."""
    for y in range(4):
        for x in range(4):
            if x == 0 and y < 3:
                yield from (0.25, -1, 3 if y == 1 else 0, 0)
            elif y == 3 and x > 0:
                yield from (0.75, -1, 0, 3 if x == 2 else 0)
            else:
                yield from (-11, -12, -13, -14)
