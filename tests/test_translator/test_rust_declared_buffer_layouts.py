"""Rust storage bindings are checked against the layout ``@buffer_layout`` declares, not always against std430.

rust-gpu places the members of a slice element by glam's Rust layout. A buffer marked ``@buffer_layout(metal)`` or
``@buffer_layout(hlsl_structured)`` is bound only when that is the layout of its MSL or HLSL source, and when Vulkan
accepts it without ``scalarBlockLayout``; any other buffer is refused.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused

METAL = """#include <metal_stdlib>
using namespace metal;
{declaration}
kernel void probe(device const T* items [[buffer(0)]], device float* outp [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {{ outp[i] = {read}; }}
"""
HLSL = """struct T {{ {members} }};
StructuredBuffer<{element}> items : register(t0);
RWStructuredBuffer<float> outp : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ outp[id.x] = {read}; }}
"""


def _rust(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=False)


def _metal(tmp_path, declaration, read):
    source = METAL.format(declaration=declaration, read=read)
    return _rust(tmp_path, "shader.metal", source)


def _hlsl(tmp_path, members, read, element="T"):
    source = HLSL.format(members=members, read=read, element=element)
    return _rust(tmp_path, "shader.hlsl", source)


@pytest.mark.parametrize(
    "declaration, read, reason",
    [
        (
            "struct T { float3 direction; float bands; float4 tint; };",
            "items[i].bands",
            "'T.bands' is at MSL offset 16, rust-gpu lays it out at offset 12",
        ),
        (
            "struct alignas(16) T { float a; float b; };",
            "items[i].b",
            "its T elements have the MSL array stride 16, rust-gpu lays them out with stride 8",
        ),
        (
            "struct T { packed_float3 d; packed_float3 e; float a; float b; };",
            "items[i].e.x",
            "'T.e' crosses a 16-byte boundary at offset 12, which Vulkan accepts only with scalarBlockLayout",
        ),
    ],
)
def test_metal_layout_rust_does_not_reproduce_is_refused(
    tmp_path, declaration, read, reason
):
    with pytest.raises(RustLoweringRefused) as error:
        _metal(tmp_path, declaration, read)
    assert reason in str(error.value)


@pytest.mark.parametrize(
    "declaration, read, element",
    [
        ("struct T { float4 a; float2 b; float2 c; };", "items[i].b.x", "T"),
        (
            "struct T { packed_float3 d; float bands; float4 t; };",
            "items[i].bands",
            "T",
        ),
        # A slice of 3-vectors is stored as 4-vectors, which is MSL's float3.
        ("typedef float3 T;", "items[i].y", "Vec4"),
    ],
)
def test_metal_layout_rust_reproduces_is_bound(tmp_path, declaration, read, element):
    assert f"items: &[{element}]" in _metal(tmp_path, declaration, read)


def test_hlsl_scalar_then_float3_is_bound(tmp_path):
    # HLSL and Rust both place b at byte 4 with a 16-byte stride; std430 would place it at 16.
    code = _hlsl(tmp_path, "float a; float3 b;", "items[id.x].b.y")
    assert "items: &[T]" in code


@pytest.mark.parametrize(
    "members, read, element, reason",
    [
        (
            "float3 a; float4 b;",
            "items[id.x].b.y",
            "T",
            "'T.b' is at HLSL structured buffer offset 12, rust-gpu lays it out at offset 16",
        ),
        (
            "float a;",
            "items[id.x].y",
            "float3",
            "'float3' has the array stride 12, which Vulkan accepts only with scalarBlockLayout",
        ),
        (
            "float3x3 m; float3 a;",
            "items[id.x].a.x",
            "T",
            "'T.m' has the column stride 12, which Vulkan accepts only with scalarBlockLayout",
        ),
        (
            "float a; float3 b[2]; float c;",
            "items[id.x].b[1].y",
            "T",
            "which Vulkan accepts only with scalarBlockLayout",
        ),
    ],
)
def test_hlsl_layout_rust_cannot_bind_is_refused(
    tmp_path, members, read, element, reason
):
    with pytest.raises(RustLoweringRefused) as error:
        _hlsl(tmp_path, members, read, element)
    assert reason in str(error.value)


def test_packed_member_of_a_metal_marked_buffer_keeps_its_offset(tmp_path):
    # The alignas needs the metal mark; d is packed, so bands is at byte 12 in MSL and in Rust.
    code = _metal(
        tmp_path,
        "struct alignas(16) T { packed_float3 d; float bands; };",
        "items[i].bands",
    )
    assert "items: &[T]" in code
