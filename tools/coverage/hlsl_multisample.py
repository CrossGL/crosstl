"""Exact WARP checks of read-only HLSL multisample texture metadata."""

from .model import VOID, Feature, Param, Result, Signature, Type

# DXC spells Texture2DMSArray as Texture2DArrayMS in the feature table.
_TEXTURES = {"Texture2DMS": "Texture2DMS", "Texture2DArrayMS": "Texture2DMSArray"}
QUERIES = tuple(
    Feature(
        "hlsl",
        "method",
        f"{owner}.{method}",
        signature,
        group=owner,
        crossgl=method,
        spelling=method,
    )
    for owner, width in (("Texture2DMS", 3), ("Texture2DArrayMS", 4))
    for method, signature in (
        ("GetDimensions", Signature(VOID, (Param(Type("uint"), "out"),) * width)),
        ("GetSamplePosition", Signature(Type("float", (2,)), (Param(Type("int")),))),
    )
)


def accepts(result: Result, runtime: str) -> bool:
    return (
        runtime == "d3d12-warp"
        and result.direction in ("input", "output")
        and not result.reference
        and not result.into
        and not result.storage_format
        and not result.storage_offset
        and not result.partner_target
        and result.feature in QUERIES
    )


def binding(result: Result, translated: bool) -> tuple[str, str, str]:
    """The original and round trip use t4. CrossGL output numbers the SRV after the two buffers."""
    register = "t2" if translated and result.direction == "output" else "t4"
    return _TEXTURES[result.feature.group], result.feature.spelling, register


def reference(feature: Feature, names, data, threads, words, unwritten):
    """Set valid sample indices and require every result and padding word of the native readback."""
    import numpy as np

    if len(data) != 1 or data[0].ndim != 1 or data[0].size < threads:
        return None
    expected = np.full(threads * words, unwritten, np.uint32)
    if feature.spelling == "GetDimensions":
        if names != ("fin",) or data[0].dtype != np.float32:
            return None
        # Width, height, optional array count and samples are all distinct.
        size = (7, 3, 4) if feature.group == "Texture2DMS" else (7, 3, 2, 4)
        values = np.tile(np.array(size, np.uint32), threads)
        rule = "four-sample texture extent"
    else:
        if names != ("iin",) or data[0].dtype != np.int32:
            return None
        # D3D12_STANDARD_MULTISAMPLE_PATTERN, in sixteenths of a pixel relative to its centre.
        positions = np.array([(-2, -6), (6, -2), (-6, 2), (2, 6)], np.float32) / 16
        indices = data[0][:threads]
        indices &= 3
        if set(indices) != {0, 1, 2, 3}:
            return None
        values = positions[indices].reshape(-1).view(np.uint32)
        rule = "standard four-sample positions"
    expected[: values.size] = values
    return expected, feature.name, values.size, rule
