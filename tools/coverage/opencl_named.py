"""Invocation-private storage in the HLSL, Slang and WGSL scalar templates."""

from __future__ import annotations

import re

from . import gles_from_opencl as shared

_DX = (
    "[numthreads(1, 1, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID) {\n"
    "    uint i = id.x;\n"
)
_ENTRY = {
    "hlsl": _DX,
    "slang": '[shader("compute")]\n' + _DX,
    "wgsl": (
        "@compute @workgroup_size(1, 1, 1)\n"
        "fn main(@builtin(global_invocation_id) id: vec3<u32>) {\n"
        "    let i = id.x;\n"
    ),
}
LANGUAGES = tuple(_ENTRY)
_INPUTS = (["fin"], ["iin"], ["fin", "iin"])
_GLOBAL_ID = (
    "    uint3 id = ((uint3)(((uint)(get_global_id(0))), "
    "((uint)(get_global_id(1))), ((uint)(get_global_id(2)))));\n"
    "    uint i = id.x;\n"
)
# 'kernel' is an ordinary local or member name in the source languages.
_SOURCE = re.compile(
    r"\b(?:groupshared|uniform|cbuffer|register|\w*Buffer\w*|numthreads|"
    r"SV_\w+|resource|texture\w*|sampler\w*)\b|@|\bvar\s*<",
    re.I,
)
_TARGET = re.compile(
    r"\b(?:__global|global|__local|local|__kernel|kernel|barrier|atomic_\w*|get_\w+_id)\b"
)


def _private(helpers, body, forbidden):
    text = helpers + "\n" + body
    return (
        not forbidden.search(text)
        and not re.search(r"\b(?:id|uin)\b|#|/\*|//|\\", text)
        and not re.search(r"\b(?:fin|iin|outp)\b", helpers)
        and shared._per_invocation(body)
    )


def _declaration(language, position, name):
    if language == "wgsl":
        scalar = "i32" if name == "iin" else "f32"
        return (
            f"@group(0) @binding({position}) var<storage, read_write> "
            f"{name}: array<{scalar}>;\n"
        )
    scalar = "int" if name == "iin" else "float"
    register = f" : register(u{position})" if language == "hlsl" else ""
    return f"RWStructuredBuffer<{scalar}> {name}{register};\n"


def inputs(language, source):
    """Verify the raw declarations, entry and access pattern before allocating buffers."""
    if language not in _ENTRY:
        return []
    for names in _INPUTS:
        declarations = "".join(
            _declaration(language, index, name)
            for index, name in enumerate([*names, "outp"])
        )
        if source.startswith(declarations):
            helpers, entry, body = source[len(declarations) :].partition(
                _ENTRY[language]
            )
            if entry and _private(helpers, body, _SOURCE):
                return names
    return []


def bounded(source, names):
    """The translated arguments preserve variable names in positional order."""
    from . import opencl_from_gles as cl

    if names not in _INPUTS or not source.startswith(cl._HEADER):
        return False
    helpers, entry, kernel = source[len(cl._HEADER) :].partition(cl._ENTRY)
    params = ", ".join(
        f"__global {'int' if name == 'iin' else 'float'}* {name}"
        for name in [*names, "outp"]
    )
    signature, index, body = kernel.partition(_GLOBAL_ID)
    return bool(
        entry
        and index
        and re.fullmatch(
            re.escape(f"({params}) {{\n") + r"(?:    float cgl_argument[0-9]+;\n)*",
            signature,
        )
        and _private(helpers, body, _TARGET)
    )
