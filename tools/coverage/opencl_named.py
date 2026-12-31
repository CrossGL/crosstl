"""Invocation-private storage in HLSL, Slang, WGSL and Rust scalar probes."""

from __future__ import annotations

import re

from . import gles_from_opencl as shared
from . import scalar_operators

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
LANGUAGES = (*_ENTRY, "rust")
_RUST_IMPORTS = """#![no_std]
use spirv_std::arch::*;
use spirv_std::glam::*;
use spirv_std::memory::{Scope, Semantics};
use spirv_std::num_traits::Float;
use spirv_std::spirv;

"""
_RUST_ENTRY = """#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(global_invocation_id)] id: UVec3,
"""
_RUST_CODE = re.compile(r"\b(?:static|extern|asm|spirv)\b|&\s*mut[\s(]+outp\b")
_RUST_ATTRIBUTE = re.compile(
    r"^ *#\[(?:derive\(Clone, Copy(?:, (?:Default|PartialEq))?\)|repr\(C\)|"
    r"allow\(non_(?:camel_case_types|upper_case_globals)\))\]\n",
    re.MULTILINE,
)
# The scalar vector-index probe uses SPIR-V intrinsics because glam's
# dynamic accessors emit a pointer Phi. Require the complete local Vec4
# initialization and both bounds before accepting any unsafe operation.
_RUST_VECTOR = re.compile(
    r"    let mut v = Vec4::new\([0-9., ]+\);\n"
    r"    let k = \(iin\[i\] & 3\) as usize;\n"
    r"    v = unsafe \{ vector_insert_dynamic\(v, k, fin\[i\]\) \};\n"
    r"    outp\[i\] = unsafe \{ vector_extract_dynamic\(v, k\) \} \* [0-9.]+ \+ "
    r"unsafe \{ vector_extract_dynamic\(v, \(k \+ 1\) & 3\) \} \* [0-9.]+ \+ v\.x;\n"
    r"(?:    if \(k != 0 && v\.x != 1\.0\) \|\| \(k != 1 && v\.y != 2\.0\)\n"
    r"        \|\| \(k != 2 && v\.z != 4\.0\) \|\| \(k != 3 && v\.w != 8\.0\) \{\n"
    r"        outp\[i\] = 1024\.0;\n    \}\n)?\}\n"
)
_RUST_KERNEL = "__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void probe"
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


def _rust_private(helpers, body):
    # Only examine the text here. The compiled source is always the original.
    if "unsafe" in helpers or "unsafe" in body:
        if helpers or not _RUST_VECTOR.fullmatch(body):
            return False
    body = _RUST_ATTRIBUTE.sub("", body)
    # A literal mask followed by a parenthesized read is a bitwise AND,
    # not the address of that storage element.
    body = re.sub(r"\b0x[\da-fA-F]+u32 & (?=\()", "", body)
    return _private(helpers, body, _RUST_CODE)


def _rust_inputs(source):
    if not source.startswith(_RUST_IMPORTS):
        return []
    helpers, found, entry = source[len(_RUST_IMPORTS) :].partition(_RUST_ENTRY)
    if not found:
        return []
    helpers = _RUST_ATTRIBUTE.sub("", helpers)
    for names in _INPUTS:
        declarations = "".join(
            f"    #[spirv(storage_buffer, descriptor_set = 0, binding = {binding})] "
            f"{name}: &{'mut ' if name == 'outp' else ''}[{'i32' if name == 'iin' else 'f32'}],\n"
            for binding, name in enumerate([*names, "outp"])
        )
        start = declarations + ") {\n    let i = id.x as usize;\n"
        if entry.startswith(start) and _rust_private(helpers, entry[len(start) :]):
            return names
    return []


def inputs(language, source, name=""):
    """Verify the raw declarations, entry and access pattern before allocating buffers."""
    source = scalar_operators.block_stores(source, name, unsuffixed=language == "rust")
    if language == "rust":
        return _rust_inputs(source)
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


def bounded(source, names, *, language, name=""):
    """The translated arguments preserve variable names in positional order."""
    from . import opencl_from_gles as cl

    if names not in _INPUTS or not source.startswith(cl._HEADER):
        return False
    rust = language == "rust"
    header = _RUST_KERNEL if rust else cl._ENTRY
    helpers, entry, kernel = source[len(cl._HEADER) :].partition(header)
    params = ", ".join(
        f"__global {'const ' if rust and name != 'outp' else ''}"
        f"{'int' if name == 'iin' else 'float'}* {name}"
        for name in [*names, "outp"]
    )
    signature = re.escape(f"({params}) {{\n") + r"(?:    float cgl_argument[0-9]+;\n)*"
    if rust:
        # Rust local constants precede the computation of the lane index.
        global_id, local_index = _GLOBAL_ID.splitlines(keepends=True)
        signature += re.escape(global_id)
        signature += r"(?:    const (?:float|int) [A-Z] = [0-9]+(?:\.[0-9]+f)?;\n)*"
        signature += re.escape(local_index)
    else:
        signature += re.escape(_GLOBAL_ID)
    match = re.match(signature, kernel)
    if not entry or not match:
        return False
    body = scalar_operators.block_stores(kernel[match.end() :], name, unsuffixed=rust)
    return _private(helpers, body, _TARGET)
