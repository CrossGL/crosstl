"""Exact WARP checks of HLSL multisample queries and loads through SRVs and UAVs."""

from dataclasses import replace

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
LOADS = tuple(
    Feature(
        "hlsl",
        "method",
        f"{owner}.Load",
        Signature(
            Type("float", (4,)),
            (Param(Type("int", (width,))), Param(Type("int"))),
        ),
        group=owner,
        crossgl="Load",
        spelling="Load",
    )
    for owner, width in (("Texture2DMS", 2), ("Texture2DArrayMS", 3))
)
# Unlike Texture2DArrayMS, the feature table uses HLSL's spelling for the UAV array.
UAV_READS = tuple(
    replace(
        probe,
        name=f"RW{_TEXTURES[probe.group]}.{probe.spelling}",
        group="RW" + _TEXTURES[probe.group],
    )
    for probe in QUERIES + LOADS
)
_PROBES = QUERIES + LOADS + UAV_READS

# The probe reads a sliding window of three or four consecutive integers. This
# cyclic de Bruijn sequence contains every triple of two-bit indices exactly once.
# A plain view reads every (x, y, sample). An array reads every (x, y, layer)
# and every (y, layer, sample), so all four samples occur in all four layers.
_COORDINATES = tuple(
    map(int, "0001002003011012013021022023031032033111211312212313213322232333")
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
        and result.feature in _PROBES
    )


def binding(result: Result, translated: bool) -> tuple[str, str, str]:
    """The HLSL generator emits a read-only SRV at t2 for a UAV that the program only reads."""
    if result.feature in UAV_READS:
        texture = result.feature.group
        if translated:
            return texture[2:], result.feature.spelling, "t2"
        return texture, result.feature.spelling, "u8"
    register = "t2" if translated and result.direction == "output" else "t4"
    return _TEXTURES[result.feature.group], result.feature.spelling, register


def reference(feature: Feature, names, data, threads, words, unwritten):
    """Set valid sample indices and require every result and padding word of the native readback."""
    import numpy as np

    if len(data) != 1 or data[0].ndim != 1 or data[0].size < threads:
        return None
    expected = np.full(threads * words, unwritten, np.uint32)
    array = feature.group in {"Texture2DArrayMS", "RWTexture2DMSArray"}
    if feature.spelling == "GetDimensions":
        if names != ("fin",) or data[0].dtype != np.float32:
            return None
        # Width, height, optional array count and samples are all distinct.
        size = (7, 3, 2, 4) if array else (7, 3, 4)
        values = np.tile(np.array(size, np.uint32), threads)
        rule = "four-sample texture extent"
    elif feature.spelling == "Load":
        count = threads + (3 if array else 2)
        if (
            names != ("iin",)
            or data[0].dtype != np.int32
            or threads != len(_COORDINATES)
            or data[0].size < count
            or words < 4
        ):
            return None
        indices = data[0][:count]
        indices[:] = (_COORDINATES * 2)[:count]
        x, y = indices[:threads], indices[1 : threads + 1]
        layers = indices[2 : threads + 2] if array else np.zeros_like(x)
        samples = indices[-threads:]
        # SampleRenderer draws one full-screen triangle per slice. Its four
        # integer-valued channels are exact in both RGBA16F and float32.
        texels = np.column_stack((x + 1, y + 5, layers + 9, samples + 13))
        values = texels.astype(np.float32).reshape(-1).view(np.uint32)
        rule = "drawn four-sample texture values"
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
