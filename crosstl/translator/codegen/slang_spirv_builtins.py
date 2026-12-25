"""Built-in inputs that Slang has no system value for, read through its inline SPIR-V.

Slang's ``GetRenderTargetSamplePosition`` is HLSL-only, and it names no fragment size, device index or streaming
multiprocessor at all. Its compiler declares the input of an ``OpLoad builtin(...)`` in a ``spirv_asm`` block, in a
helper as in an entry point, so each such built-in becomes a function that loads it. A program that reads one compiles
to SPIR-V only; the names are GLSL's, and so are the types.
"""

from __future__ import annotations

from .spirv_extension_builtins import (
    extension_any_stage_builtin_info,
    extension_builtin_info,
    extension_builtin_requirement,
)

__all__ = ["slang_spirv_builtin"]

_TYPES = {
    "bool": "bool",
    "int": "int",
    "ivec2": "int2",
    "uint": "uint",
    "vec2": "float2",
    "vec3": "float3",
}
_DENSITY = ("FragmentDensityEXT", "SPV_EXT_fragment_invocation_density")
# GLSL type, SPIR-V built-in, capability and extension.
_CORE = {
    "gl_SamplePosition": ("vec2", "SamplePosition", "SampleRateShading", None),
    "gl_FragSizeEXT": ("ivec2", "FragSizeEXT", *_DENSITY),
    "gl_FragInvocationCountEXT": ("int", "FragInvocationCountEXT", *_DENSITY),
}


def _description(name):
    known = _CORE.get(name)
    if known is not None:
        return known
    info = extension_any_stage_builtin_info(name) or extension_builtin_info(name)
    if info is None or info[0] not in _TYPES:
        return None
    return (info[0], info[1], *extension_builtin_requirement(info[1]))


def slang_spirv_builtin(codegen, name):
    """The call that reads the built-in ``name``, whose function ``codegen`` then writes, or ``None``."""
    description = _description(name)
    if description is None:
        return None
    declared, builtin, capability, extension = description
    value = _TYPES[declared]
    helper = f"cgl_{name[3:]}"
    lines = [f"OpCapability {capability};"] if capability else []
    lines += [f'OpExtension "{extension}";'] if extension else []
    lines.append(f"result:$${value} = OpLoad builtin({builtin}:{value});")
    body = "\n".join(f"        {line}" for line in lines)
    codegen.helper_functions.setdefault(
        helper, f"{value} {helper}()\n{{\n    return spirv_asm {{\n{body}\n    }};\n}}"
    )
    return f"{helper}()"
