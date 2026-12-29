"""Check Slang's HLSL implementation of dst before judging a Vulkan translation."""

from __future__ import annotations

from .model import PAIR, Feature, Param, Result, Signature, Type

COMPILERS = "slangc (HLSL) then dxc"
_FLOAT4 = Type("float", (4,))
_PROBE = Feature(
    "slang",
    "function",
    "dst",
    Signature(_FLOAT4, (Param(_FLOAT4), Param(_FLOAT4))),
    group="hlsl",
    crossgl="dst",
)


def accepts(result: Result) -> bool:
    """Leave the direct Slang compiler check on both backend rows."""
    return (
        result.direction == PAIR
        and result.feature == _PROBE
        and not result.reference
        and result.into in {"gles", "glsl", "hlsl", "rust"}
    )


def reference(names, data, threads, words, span, unwritten):
    """Check all four components, including the constant and both copied components."""
    import numpy as np

    if (
        names != ("fin",)
        or len(data) != 1
        or data[0].dtype != np.float32
        or data[0].shape != (threads + span,)
        or not np.isfinite(data[0]).all()
    ):
        return None
    # Invocation i takes a from fin[i..i+3] and b from fin[i+4..i+7].
    fin = data[0]
    expected = np.full(threads * words, unwritten, np.uint32)
    lanes = expected[: 4 * threads].view(np.float32).reshape(threads, 4)
    lanes[:, 0] = 1
    lanes[:, 1] = fin[1 : threads + 1] * fin[5 : threads + 5]
    lanes[:, 2] = fin[2 : threads + 2]
    lanes[:, 3] = fin[7 : threads + 7]
    return expected, f"dst via {COMPILERS}", 4 * threads, "1, a.y * b.y, a.z, b.w"
