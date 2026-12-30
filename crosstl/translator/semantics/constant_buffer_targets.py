"""How each target's own constant buffers place the members of a ``ConstantBuffer<T>``."""

from __future__ import annotations

__all__ = ["NO_CONSTANT_BUFFER", "TARGET_LAYOUTS", "WIDENING_TARGETS"]

# WGSL has no ConstantBuffer<T>, so each one becomes a block, which holds its layout.
NO_CONSTANT_BUFFER = "none"

# Each target's own constant-buffer layout: a buffer declared with it needs no block.
TARGET_LAYOUTS = {
    "opengl": "std140",
    "glsl": "std140",
    "webgl": "std140",
    "vulkan": "std140",
    "spirv": "std140",
    "directx": "hlsl_cbuffer",
    "hlsl": "hlsl_cbuffer",
    "dx11": "hlsl_cbuffer",
    "dx12": "hlsl_cbuffer",
    "d3d11": "hlsl_cbuffer",
    "d3d12": "hlsl_cbuffer",
    "metal": "metal",
    "slang": "std140",
    "wgsl": NO_CONSTANT_BUFFER,
}

# The targets that declare a member of 8 or 16 bits as one of 32 bits, so that only a block keeps its bytes.
WIDENING_TARGETS = frozenset({"opengl", "glsl", "webgl", "gles", "opengles"})
