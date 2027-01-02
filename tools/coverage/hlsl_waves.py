"""Compare Shader Model 6.10 group-wave queries with the device's measured wave layout."""

from .model import DIRECTIONS, Feature, Result, Signature, Type
from .validators import HLSL_PREVIEW

QUERIES = tuple(
    Feature(
        "hlsl",
        "function",
        name,
        Signature(Type("uint"), ()),
        group="intrinsics",
        crossgl=name,
        target=HLSL_PREVIEW,
    )
    for name in ("GetGroupWaveCount", "GetGroupWaveIndex")
)


def accepts(result: Result, runtime: str) -> bool:
    """Only the two direct compute rows have both shaders checked with the preview."""
    return (
        runtime == "vulkan-lavapipe"
        and result.direction in DIRECTIONS
        and not result.into
        and not result.reference
        and result.feature in QUERIES
    )


def layout(threads: int) -> str:
    """Record the width, lane and minimum active invocation of every wave using SM 6.9."""
    return f"""RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<uint> outp : register(u1);
[numthreads({threads}, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint i = id.x;
    outp[i] = (WaveGetLaneCount() << 16) | (WaveGetLaneIndex() << 8) | WaveActiveMin(i);
}}
"""


def verified(name, index, roles, outputs, threads, words, unwritten):
    """Check the native result against a separate dispatch, including each partially active wave."""
    import numpy as np

    from .hlsl_texels import complete

    device = None
    for role in ("native", "layout", "translated"):
        record = roles.get(role, {})
        if role == "translated" and record.get("outcome") != "preserved":
            continue
        receipt = record.get("execution") or {}
        if (
            record.get("outcome") != "preserved"
            or not complete(record, f"{index:05d}-{role}", outputs, threads * words)
            or (device and device != receipt["device"])
        ):
            return False
        device = receipt["device"]
    native = outputs[f"{index:05d}-native"]
    measured = outputs[f"{index:05d}-layout"]
    if any(np.any(values[threads:] != unwritten) for values in (native, measured)):
        return False

    # Invocations from a wave need not be adjacent. Group by the minimum
    # active invocation. Each member must have a distinct lane in the wave.
    groups = {}
    width = int(measured[0]) >> 16
    if width < 1 or width > 128 or width & (width - 1):
        return False
    for i, packed in enumerate(measured[:threads].tolist()):
        first = packed & 255
        lane = (packed >> 8) & 255
        if (
            packed >> 16 != width
            or lane >= width
            or (first not in groups and first != i)
        ):
            return False
        members = groups.setdefault(first, {})
        if lane in members:
            return False
        members[lane] = int(native[i])
    count = len(groups)
    if count < 2:
        return False
    if name == "GetGroupWaveCount":
        return bool(np.all(native[:threads] == count))
    # Let the device assign IDs. Require one distinct, in-range ID per wave.
    return all(len(set(group.values())) == 1 for group in groups.values()) and set(
        native[:threads]
    ) == set(range(count))
