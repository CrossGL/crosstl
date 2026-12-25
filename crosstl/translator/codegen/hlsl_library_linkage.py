"""Linkage of the functions in an HLSL shader library.

Ray tracing shaders compile as a library, and ``dxc -default-linkage external`` exports all its functions, so that
another library can call them. An exported function may not take or return a resource: DXC then reports "Exported function
must not contain a resource in parameter or return type". :func:`internal_resource_functions` declares the functions
that do ``static``, so they stay inside the library.
"""

import re

from ..ast import ShaderStage

__all__ = ["internal_resource_functions"]

_LIBRARY_STAGES = frozenset(
    {
        ShaderStage.RAY_GENERATION,
        ShaderStage.RAY_INTERSECTION,
        ShaderStage.RAY_CLOSEST_HIT,
        ShaderStage.RAY_MISS,
        ShaderStage.RAY_ANY_HIT,
        ShaderStage.RAY_CALLABLE,
    }
)
# A function that starts a line, up to its body or the semicolon of its declaration.
_FUNCTION = re.compile(
    r"^(?!static\b)(?=[A-Za-z_][\w<>, ]*\s[A-Za-z_]\w*\((?P<parameters>[^;{}]*)\)\s*[;{])",
    re.MULTILINE,
)
_RESOURCE = re.compile(
    r"\b(?:\w*(?:AddressBuffer|StructuredBuffer|ConstantBuffer|TextureBuffer)|RaytracingAccelerationStructure"
    r"|(?:RW|RasterizerOrdered)?(?:Buffer<|Texture(?:1D|2D|3D|Cube)\w*)|FeedbackTexture\w+"
    r"|Sampler(?:Comparison)?State)"
)


def internal_resource_functions(program, code):
    """``code`` with every function that takes a resource declared ``static``, when ``program`` is a library."""
    if not _LIBRARY_STAGES & set(getattr(program, "stages", None) or {}):
        return code
    return _FUNCTION.sub(
        lambda match: "static " if _RESOURCE.search(match["parameters"]) else "", code
    )
