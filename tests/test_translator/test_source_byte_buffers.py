"""Buffers of 8- and 16-bit vectors that no target widens: their bytes stay those of the source program.

GLSL, SPIR-V and WGSL output gives a ``half`` of a buffer 32 bits. That has no meaning for ``packed_half3``, whose
elements are three halves apart, or for a structure with one. The kernels run on bytes that numpy lays out by the rules
of the source language.
"""

import re

import numpy as np
import pytest

import crosstl
from crosstl.project import ProjectConfig, translate_project
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

COUNT = 4


def _structure(names, formats, offsets, size):
    return np.dtype(
        {"names": names, "formats": formats, "offsets": offsets, "itemsize": size}
    )


HALF3, BYTE3 = ("<f2", 3), ("u1", 3)
# A half3 takes eight bytes in a Metal structure and a packed_half3 six.
MIXED = _structure(
    ["n", "a", "t", "f", "c"],
    [HALF3, "<f2", HALF3, "<u2", ("u1", 4)],
    [0, 8, 10, 16, 20],
    24,
)
VERTEX = _structure(
    ["n", "a", "c", "w", "p"],
    [HALF3, "<f2", BYTE3, "u1", ("<f4", 3)],
    [0, 6, 8, 11, 12],
    24,
)
# CUDA aligns short3 to two bytes and uchar3 to one.
RECORD = _structure(
    ["n", "f", "c", "w"], [("<i2", 3), "u1", BYTE3, "<f4"], [0, 6, 7, 12], 16
)


def _packed_halves(data):
    data[:] = data + [[i, i + 1, i + 2] for i in range(COUNT)]
    return data[:, 1]


def _mixed(data):
    data["n"] = [[i, 1.5, 2] for i in range(COUNT)]
    data["t"][:, 1] = 4
    data["c"][:, 3] += 250
    return 1.5 + data["a"] + data["t"][:, 2] + data["f"] + data["c"][:, 3]


def _vertices(data):
    return data["n"][:, 0] + data["c"][:, 1] * 10.0 + data["w"] + data["p"][:, 2]


def _grey(data):
    grey = data.sum(axis=1, dtype=int) // 3
    data[:, 0], data[:, 2] = grey, 255 - data[:, 2]
    return grey


def _records(data):
    data["n"][:, 1] = data["c"][:, 0]
    data["c"][:, 2] = 77
    return data["n"][:, 2] + data["w"]


METAL_KERNEL = """
#include <metal_stdlib>
using namespace metal;
DECLARED
kernel void k(device TYPE* b [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) { BODY }
"""


def _metal(declared, name, body):
    source = METAL_KERNEL.replace("DECLARED", declared).replace("TYPE", name)
    return source.replace("BODY", body), ".metal"


PROGRAMS = {
    "packed halves": (
        *_metal("", "packed_half3", "b[i] += half3(i, i + 1, i + 2); o[i] = b[i].y;"),
        np.dtype(HALF3),
        _packed_halves,
    ),
    "a structure of halves and bytes": (
        *_metal(
            "struct V { half3 n; half a; packed_half3 t; ushort f; uchar4 c; };",
            "V",
            "b[i].n = half3(i, 1.5, 2); b[i].t.y = 4; b[i].c.w += 250; "
            "o[i] = b[i].n.y + b[i].a + b[i].t.z + b[i].f + b[i].c.w;",
        ),
        MIXED,
        _mixed,
    ),
    "a packed vertex": (
        *_metal(
            "struct V { packed_half3 n; half a; packed_uchar3 c; uchar w; packed_float3 p; };",
            "V",
            "V v = b[i]; o[i] = v.n.x + v.c.y * 10 + b[i].w + b[i].p.z;",
        ),
        VERTEX,
        _vertices,
    ),
    "a CUDA image": (
        """__global__ void k(uchar3* b, float* o) {
          int i = threadIdx.x + blockIdx.x * blockDim.x; uchar3 p = b[i];
          unsigned char g = (p.x + p.y + p.z) / 3; b[i] = make_uchar3(g, p.y, 255 - p.z); o[i] = g; }""",
        ".cu",
        np.dtype(BYTE3),
        _grey,
    ),
    "a CUDA structure": (
        """struct V { short3 n; unsigned char f; uchar3 c; float w; };
        __global__ void k(V* b, float* o) {
          int i = threadIdx.x + blockIdx.x * blockDim.x;
          b[i].n.y = b[i].c.x; b[i].c.z = 77; o[i] = b[i].n.z + b[i].w; }""",
        ".cu",
        RECORD,
        _records,
    ),
}


def _filled(layout):
    """``COUNT`` elements of ``layout`` with small numbers that differ."""
    data = np.zeros(COUNT, layout)
    fields = [data[name] for name in layout.names or ()] or [data]
    for start, field in enumerate(fields):
        field[...] = np.arange(field.size).reshape(field.shape) % 40 + start + 1
    return data


# Rust output refuses these layouts: rust-gpu places members and elements at its own offsets.
@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
@pytest.mark.parametrize("program", PROGRAMS)
def test_kernels_read_and_write_the_bytes_of_the_source(tmp_path, program, target):
    source, suffix, layout, apply = PROGRAMS[program]
    data = _filled(layout)
    buffers = [("B", list(data.tobytes())), ("f", [0.0] * COUNT)]
    # HLSL output widens the bytes of a structure by default, as its layout rules allow it.
    options = {"narrow_buffer_layout": "source"} if target == "directx" else {}
    written, results = kernel_values(
        tmp_path, source, target, buffers, COUNT, suffix, dx_layout=True, **options
    )
    expected = apply(data).astype("f4").tolist()
    assert results == expected
    assert bytes(int(byte) for byte in written) == data.tobytes()


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl"])
def test_a_buffer_that_can_be_widened_still_is(tmp_path, target):
    source, suffix = _metal("", "half", "o[i] = b[i];")
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert ">> 16" not in code and "16u" not in code


@pytest.mark.parametrize("target", ["hlsl", "glsl", "spirv", "wgsl", "slang"])
def test_vertices_in_a_vertex_function(tmp_path, target):
    path = tmp_path / "vertex.metal"
    path.write_text("""
#include <metal_stdlib>
using namespace metal;
struct V { packed_half3 n; half a; packed_uchar3 c; uchar w; packed_float3 p; };
struct O { float4 p [[position]]; half4 c; };
vertex O v(const device V* b [[buffer(0)]], uint i [[vertex_id]]) {
  O o; o.p = float4(float3(b[i].p), 1); o.c = half4(half3(uchar3(b[i].c)) / 255.0h, b[i].n.x); return o;
}
""")
    backend = {"hlsl": "directx", "glsl": "opengl", "spirv": "vulkan"}.get(
        target, target
    )
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    if validators.available(target):
        verdict = validators.validate(target, code, "vertex")
        assert verdict.accepted, verdict.log + code


def test_a_report_names_the_layout(tmp_path):
    source, suffix = _metal("", "packed_half3", "o[i] = b[i].y;")
    (tmp_path / f"packed{suffix}").write_text(source)
    (tmp_path / f"plain{suffix}").write_text(_metal("", "half", "o[i] = b[i];")[0])
    config = ProjectConfig(
        root=tmp_path,
        source_roots=(".",),
        include_patterns=("*.metal",),
        targets=("opengl", "metal"),
        output_dir="out",
    )
    layouts = {
        (artifact["source"], artifact["target"]): (
            artifact["provenance"].get("narrowBufferLayout")
        )
        for artifact in translate_project(config).to_json()["artifacts"]
    }
    assert layouts.pop(("packed.metal", "opengl")) == "source"
    assert set(layouts.values()) == {None} and len(layouts) == 3


BYTE_MEMBERS = """#version 450
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
struct V { u8vec3 c; int8_t s; f16vec2 h; u8vec4 k; float z; };
layout(std140, binding = 0) uniform U { uint8_t e[3]; u8vec3 f; i8vec2 g[2]; f16vec3 j; uint8_t l; V v; } u;
layout(std430, binding = 1) buffer O { float o[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    o[i] = float(u.e[i]) + float(u.f.z) + float(u.g[1].y) + float(u.j.z) + float(u.l) + float(u.v.s) + u.v.z;
}
"""


def test_metal_places_the_bytes_of_a_block(tmp_path):
    path = tmp_path / "kernel.comp"
    path.write_text(BYTE_MEMBERS)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    declared = {
        name: [line.strip() for line in body.strip().split("\n")]
        for name, body in re.findall(r"struct (\w+) \{\n(.*?)\n\};", code, re.S)
    }
    # e at 0, f 48, g 64, j 96, l 102 and v at 112; c at 0 in V, s 3, h 4, k 8 and z 12.
    assert declared == {
        "V": ["packed_uchar3 c;", "char s;", "half2 h;", "uchar4 k;", "float z;"],
        "U": [
            "array<uchar4, 4> e[3];",
            "packed_uchar3 f;",
            "char _pad2[13];",
            "array<char4, 4> g[2];",
            "packed_half3 j;",
            "uchar l;",
            "char _pad5[9];",
            "V v;",
        ],
    }
    assert "u.e[i][0].x" in code and "u.g[1][0].xy" in code
    if validators.available("metal"):
        verdict = validators.validate("metal", code)
        assert verdict.accepted, verdict.log + code


def test_metal_buffers_of_byte_vectors_with_std430_strides(tmp_path):
    path = tmp_path / "kernel.slang"
    path.write_text("""struct V { uint8_t3 c; int8_t s; float16_t2 h; float z; };
StructuredBuffer<V> b;
RWStructuredBuffer<uint8_t3> q;
RWStructuredBuffer<float> o;
[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 i : SV_DispatchThreadID) { q[i.x] = b[i.x].c; o[i.x] = b[i.x].s + b[i.x].z; }
""")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "packed_uchar3 c;\n    char s;\n    half2 h;" in code
    assert "device uchar3* q" in code
    if validators.available("metal"):
        verdict = validators.validate("metal", code)
        assert verdict.accepted, verdict.log + code
