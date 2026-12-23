"""Uniform-metal-vector and struct-buffer-metal-vector probes: a constants block and a storage buffer whose struct puts
floats after a three-component vector where MSL's natural layout puts them, in every language.

MSL sizes a ``float3`` as 16 bytes (MSL 3.2 section 2.2 and table 2.4), so a float after one is at offset 16, where
std140, std430, a cbuffer, a structured buffer and WGSL all put it at 12. The probes of ``uniform-vector-packing`` and
``struct-buffer-packing`` declare a ``packed_float3`` in Metal to measure offset 12, so they say nothing about a plain
``float3``, which is what most Metal structs declare. The host fills a buffer once, so a translation has to read each
member at its Metal offset. CrossGL marks the rule with ``@buffer_layout(metal)``.

``vec3 a; float b; float c; vec2 g;`` puts ``b``, ``c`` and ``g`` at 16, 20 and 24 in the constants block, and ``vec3 a;
float b;`` puts ``b`` at 16 in a 32-byte element. OpenCL C sizes a ``float3`` alike (OpenCL C specification, "Alignment
of Types"), so its probes declare the same members, and Mojo, which has no three-component vector, declares a
four-component one. Every other language declares the bytes in between as floats. WebGL 2 has no storage buffers.
"""

from __future__ import annotations

from .base import ABSENT, Template
from .statements import c_text

NAMES = ("uniform-metal-vector", "struct-buffer-metal-vector")
UNIFORM, STORAGE = NAMES

_RULE = "metal"
_READ = (
    "outp[i] = fin[i] * ({0}a.x + {0}a.y * 2.0 + {0}a.z * 4.0 + {0}b * 8.0 + {0}c * 16.0"
    " + {0}g.x * 0.5 + {0}g.y * 0.25);"
)
_WRITE = (
    "outp[i].a = $vec3(fin[i], 1.0, fin[i] * 2.0);\noutp[i].b = outp[i].a.x + outp[i].a.z;\n"
    "outp[i].a.y += outp[i].b * 0.5;"
)


def _members(vector: str, two: str) -> str:
    return f"    {vector} a;\n    float b;\n    float c;\n    {two} g;"


def _padded(vector: str, two: str) -> str:
    return f"    {vector} a;\n    float pad0;\n    float b;\n    float c;\n    {two} g;"


# The four bytes after ``a``, and the twelve that round the element up to 32 bytes.
def _element(vector: str) -> str:
    return (
        f"struct Aligned {{\n    {vector} a;\n    float pad0;\n    float b;\n    float pad1;\n    float pad2;\n"
        "    float pad3;\n};"
    )


def _glsl(head: str) -> dict[str, Template]:
    return {
        UNIFORM: Template(
            _READ.format(""), f"{head}\n{_padded('$vec3', '$vec2')}\n}};"
        ),
        STORAGE: Template(_WRITE, prelude=_element("$vec3"), output="Aligned"),
    }


GLSL = _glsl("layout(std140, binding = 3) uniform Params {")
WEBGL = {**_glsl("layout(std140) uniform Params {"), STORAGE: ABSENT}

# slangc lays out a plain cbuffer by std140 for SPIR-V, so HLSL and Slang name every member's offset.
FAMILY = {
    UNIFORM: Template(
        _READ.format(""),
        "cbuffer Params : register(b3) {\n    float3 a : packoffset(c0);\n    float b : packoffset(c1);\n"
        "    float c : packoffset(c1.y);\n    float2 g : packoffset(c1.z);\n};",
    ),
    STORAGE: Template(_WRITE, prelude=_element("float3"), output="Aligned"),
}

CROSSGL = {
    UNIFORM: Template(
        _READ.format(""),
        prelude=f"cbuffer Params @binding(3) @buffer_layout({_RULE}) {{\n{_members('$vec3', '$vec2')}\n}};",
    ),
    STORAGE: Template(
        _WRITE,
        prelude="struct Aligned {\n    $vec3 a;\n    float b;\n};",
        output="Aligned",
        layout=_RULE,
    ),
}

METAL = {
    UNIFORM: Template(
        _READ.format("params."),
        f"struct Params {{\n{_members('float3', 'float2')}\n}};",
        params="constant Params& params [[buffer(3)]]",
    ),
    STORAGE: Template(
        _WRITE,
        prelude="struct Aligned {\n    float3 a;\n    float b;\n};",
        output="Aligned",
    ),
}

WGSL = {
    UNIFORM: Template(
        _READ.format("params."),
        "struct Params {\n    a: vec3<f32>,\n    pad0: f32,\n    b: f32,\n    c: f32,\n    g: vec2<f32>,\n}\n"
        "@group(0) @binding(3) var<uniform> params: Params;",
    ),
    STORAGE: Template(
        _WRITE,
        "struct Aligned {\n    a: vec3<f32>,\n    pad0: f32,\n    b: f32,\n}",
        output="Aligned",
    ),
}

CUDA = {
    UNIFORM: Template(
        c_text(_READ.format("params."), "unsigned int"),
        f"struct Params {{\n{_padded('float3', 'float2')}\n}};\n__constant__ Params params;",
    ),
    STORAGE: Template(
        c_text(_WRITE.replace("$vec3(", "make_float3("), "unsigned int"),
        _element("float3"),
        output="Aligned",
    ),
}

OPENCL = {
    UNIFORM: Template(
        c_text(_READ.format("params."), "uint"),
        f"typedef struct {{\n{_members('float3', 'float2')}\n}} Params;",
        params="const Params params",
    ),
    STORAGE: Template(
        c_text(_WRITE.replace("$vec3(", "(float3)("), "uint"),
        "typedef struct {\n    float3 a;\n    float b;\n} Aligned;",
        output="Aligned",
    ),
}

_RUST_DERIVE = "#[derive(Clone, Copy, Default)]\n#[repr(C)]\n"
RUST = {
    UNIFORM: Template(
        _READ.format("params."),
        f"{_RUST_DERIVE}pub struct Params {{\n    a: Vec3,\n    pad0: f32,\n    b: f32,\n    c: f32,\n    g: Vec2,\n}}",
        params="#[spirv(uniform, descriptor_set = 0, binding = 3)] params: &Params",
    ),
    STORAGE: Template(
        _WRITE.replace("$vec3(", "$vec3::new("),
        f"{_RUST_DERIVE}pub struct Aligned {{\n    a: Vec3,\n    pad0: f32,\n    b: f32,\n    pad1: f32,\n"
        "    pad2: f32,\n    pad3: f32,\n}",
        output="Aligned",
    ),
}

MOJO = {
    UNIFORM: Template(
        "outp[i] = fin[i] * (params.a[0] + params.a[1] * 2.0 + params.a[2] * 4.0 + params.b * 8.0"
        " + params.c * 16.0 + params.g[0] * 0.5 + params.g[1] * 0.25)",
        "@fieldwise_init\nstruct Params(TrivialRegisterPassable):\n    var a: SIMD[DType.float32, 4]\n"
        "    var b: Float32\n    var c: Float32\n    var g: $vec2",
        params="params: Params",
    ),
    STORAGE: Template(
        # One lane at a time, so that the fourth, which no other probe writes, keeps the buffer's bytes.
        "outp[i].a[0] = fin[i]\noutp[i].a[1] = 1.0\noutp[i].a[2] = fin[i] * 2.0\n"
        "outp[i].b = outp[i].a[0] + outp[i].a[2]\noutp[i].a[1] += outp[i].b * 0.5",
        "@fieldwise_init\nstruct Aligned(TrivialRegisterPassable):\n    var a: SIMD[DType.float32, 4]\n"
        "    var b: Float32",
        output="Aligned",
    ),
}
