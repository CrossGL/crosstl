"""Exercise both reachable slots of the unbounded HLSL texture array on WARP."""

from .model import DIRECTIONS, Feature, Result

ARRAY = Feature(
    "hlsl",
    "resource",
    "unsized-array-of-textures",
    None,
    group="Capability.RuntimeDescriptorArray OpTypeRuntimeArray Dim.2D",
)


def accepts(result: Result, runtime: str) -> bool:
    return (
        runtime == "d3d12-warp"
        and result.feature == ARRAY
        and result.direction in DIRECTIONS
        and not result.into
        and not result.reference
        and not result.partner_target
        and not result.storage_offset
        and not result.storage_format
    )


def readbacks(names, data, threads, words, unwritten):
    """Check the selected descriptor, point addressing and every untouched output word."""
    import numpy as np

    if names != ("fin",) or len(data) != 1:
        return None
    (source,) = data
    if source.dtype != np.float32 or source.ndim != 1 or len(source) < threads:
        return None
    # Keep coordinates off column boundaries and include wrapping in both directions.
    coordinates = (np.arange(len(source), dtype=np.float32) - 31.5) / 16

    def launch(index):
        payload = coordinates.copy()
        # All lanes select the same texture using the low bit of int(fin[0]).
        # Both selectors address the same texel within their respective images.
        payload[0] = 2.125 + index
        x = np.floor(np.mod(payload[:threads], 1) * 4).astype(int)
        # directx_resources.contents writes RGBA32F in row-major order. The
        # shader reads red on row two of the 4 by 4 base level at v = 0.5.
        red = (1021 * index + 4 * (8 + x)) % 251 + 1
        expected = np.full(threads * words, unwritten, np.uint32)
        expected[:threads] = (red.astype(np.float32) / 8).view(np.uint32)
        return (payload,), (expected, ARRAY.name, threads, f"sampled texture {index}")

    return launch(0), launch(1)
