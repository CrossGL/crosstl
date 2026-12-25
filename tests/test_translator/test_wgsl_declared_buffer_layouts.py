"""WGSL storage buffers reproduce a declared Metal or HLSL element layout.

WGSL places the members of a ``var<storage>`` struct by the std430 rules, so a buffer marked ``@buffer_layout(metal)``
or ``@buffer_layout(hlsl_structured)`` whose layout differs becomes ``array<u32>`` with every access at the marked
offset, or is refused.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.translator.semantics.structured_layouts import (
    StructuredLayoutUnsupportedError,
)

METAL = """#include <metal_stdlib>
using namespace metal;
{structs}
kernel void probe({access} T* items [[buffer(0)]], device float* outp [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {{
    {body}
}}
"""
LIGHT = "struct T { float3 direction; float bands; float4 tint; };"
HLSL = """
struct T {{ {members} }};
RWStructuredBuffer<T> items : register(u0);
RWStructuredBuffer<float> outp : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ {body} }}
"""


def _wgsl(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    return re.sub(r"\s+", " ", code)


def _metal(tmp_path, body, structs=LIGHT, access="device"):
    source = METAL.format(structs=structs, access=access, body=body)
    return _wgsl(tmp_path, "shader.metal", source)


def _hlsl(tmp_path, members, body):
    return _wgsl(tmp_path, "shader.hlsl", HLSL.format(members=members, body=body))


def test_metal_float3_then_scalar_is_read_at_the_msl_offsets(tmp_path):
    code = _metal(
        tmp_path, "outp[i] = items[i].bands + items[i].tint.x;", access="device const"
    )
    assert "var<storage, read> items: array<u32>;" in code
    # MSL: bands at byte 16, tint at 32, stride 48.
    assert (
        "outp[i] = (bitcast<f32>(items[((u32(i) * 12u) + 4u)])"
        " + bitcast<f32>(items[((u32(i) * 12u) + 8u)]));"
    ) in code


def test_metal_struct_store_leaves_the_padding_words(tmp_path):
    code = _metal(tmp_path, "T value = items[i]; items[i + 1] = value;")
    stored = re.findall(r"items\[\(cgl_base_ \+ (\d+)u\)\] = bitcast<u32>", code)
    assert [int(word) for word in stored] == [0, 1, 2, 4, 8, 9, 10, 11]


def test_metal_nested_array_uses_the_msl_strides(tmp_path):
    structs = "struct Inner { float3 p; float q; };\nstruct T { Inner a[2]; float z; };"
    code = _metal(tmp_path, "outp[i] = items[i].a[1].q + items[i].z;", structs)
    # Inner takes 32 bytes in MSL and 16 in WGSL; T takes 80.
    assert "items[((u32(i) * 20u) + 12u)]" in code
    assert "items[((u32(i) * 20u) + 16u)]" in code


def test_hlsl_scalar_then_float3_is_read_at_the_hlsl_offsets(tmp_path):
    code = _hlsl(tmp_path, "float a; float3 b;", "outp[id.x] = items[id.x].b.y;")
    assert "items: array<u32>;" in code
    # HLSL: b at byte 4, stride 16.
    assert "outp[id.x] = bitcast<f32>(items[((u32(id.x) * 4u) + 2u)]);" in code


def test_hlsl_atomic_member_works_on_its_word(tmp_path):
    code = _hlsl(
        tmp_path, "float a; float3 b; uint n;", "InterlockedAdd(items[id.x].n, 1u);"
    )
    assert "items: array<atomic<u32>>;" in code
    assert "atomicAdd(&items[((u32(id.x) * 5u) + 4u)], 1u);" in code


def test_a_layout_wgsl_already_gives_is_unchanged(tmp_path):
    body = "outp[i] = items[i].b;"
    code = _metal(tmp_path, body, "struct T { float4 a; float b; };")
    assert "items: array<T>;" in code
    assert "outp[i] = items[i].b;" in code


def test_hlsl_matrix_member_reads_its_word(tmp_path):
    code = _hlsl(tmp_path, "float a; float3x3 m;", "outp[id.x] = items[id.x].m[1][2];")
    assert "items: array<u32>;" in code
    # m starts at word 1 and its column 2 at word 7; an element takes 10 words.
    assert "outp[id.x] = bitcast<f32>(items[((u32(id.x) * 10u) + 8u)]);" in code


def test_an_element_that_words_cannot_carry_is_refused(tmp_path):
    with pytest.raises(StructuredLayoutUnsupportedError, match="matrix"):
        _hlsl(tmp_path, "float a; double3x3 m;", "outp[id.x] = items[id.x].a;")
