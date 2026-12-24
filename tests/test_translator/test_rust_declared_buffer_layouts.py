"""A Rust storage buffer keeps the bytes that ``@buffer_layout`` declares.

rust-gpu places the members of a slice element by glam's Rust layout. A buffer marked ``@buffer_layout(metal)`` or
``@buffer_layout(hlsl_structured)`` is a slice of its element type when that is the layout of its MSL or HLSL source
and Vulkan accepts it without ``scalarBlockLayout``. Any other buffer is a slice of 32-bit words that the kernel reads
and writes at the declared offsets; it was refused before.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tools.coverage import validators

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


def _word(stride, word):
    index = f"((i as u32) * {stride})" if stride > 1 else "(i as u32)"
    return f"outp[i as usize] = (f32::from_bits((items[({index} + {word}) as usize])));"


def _accept(code):
    if validators.available("rust"):
        verdict = validators.validate("rust", code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "declaration, read, stride, word",
    [
        # MSL places bands at byte 16, rust-gpu at byte 12.
        (
            "struct T { float3 direction; float bands; float4 tint; };",
            "items[i].bands",
            12,
            4,
        ),
        # The alignas widens the elements to 16 bytes.
        ("struct alignas(16) T { float a; float b; };", "items[i].b", 4, 1),
        # Vulkan accepts e, which crosses a 16-byte boundary, only with scalarBlockLayout.
        (
            "struct T { packed_float3 d; packed_float3 e; float a; float b; };",
            "items[i].e.x",
            8,
            3,
        ),
    ],
)
def test_metal_layout_rust_does_not_reproduce_is_read_as_words(
    tmp_path, declaration, read, stride, word
):
    code = _metal(tmp_path, declaration, read)
    assert "items: &[u32]" in code
    assert _word(stride, word) in code
    _accept(code)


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
    "members, read, element, stride, word",
    [
        # HLSL places b at byte 12, rust-gpu at byte 16.
        ("float3 a; float4 b;", "items[id.x].b.y", "T", 7, 4),
        # Vulkan accepts the 12-byte strides only with scalarBlockLayout.
        ("float a;", "items[id.x].y", "float3", 3, 1),
        ("float a; float3 b[2]; float c;", "items[id.x].b[1].y", "T", 8, 5),
    ],
)
def test_hlsl_layout_rust_cannot_bind_is_read_as_words(
    tmp_path, members, read, element, stride, word
):
    code = _hlsl(tmp_path, members, read, element)
    assert "items: &[u32]" in code
    assert _word(stride, word).replace("i as", "id.x as") in code
    _accept(code)


def test_array_whose_second_element_crosses_16_bytes_is_read_as_words(tmp_path):
    """``v`` is at 4 bytes in the first element and at 28, across a 16-byte boundary, in the second."""
    inner = "struct E { float a; float2 v; float b; float2 w; };\n"
    source = inner + HLSL.format(
        members="E e[{count}];", read="items[id.x].e[0].v.y", element="T"
    )
    pair = _rust(tmp_path, "pair.hlsl", source.replace("{count}", "2"))
    assert "items: &[u32]" in pair
    _accept(pair)
    single = _rust(tmp_path, "single.hlsl", source.replace("{count}", "1"))
    assert "items: &[T]" in single
    _accept(single)


def test_every_value_of_a_word_buffer_keeps_its_offset(tmp_path):
    source = """
struct P { float a; int3 b; float3 c[2]; };
RWStructuredBuffer<P> p : register(u0);
[numthreads(1, 1, 1)]
void main() {
    P q = p[1];
    q.c[1].y += 2.0;
    p[0] = q;
}
"""
    code = _rust(tmp_path, "shader.hlsl", source)
    assert "p: &mut [u32]" in code
    # a is word 0, b starts at 1 and c at 4 with a stride of three words, so an element has ten.
    assert "p[(base + 2) as usize] = (((value.b.y) as u32));" in code
    assert "p[(base + 8) as usize] = ((value.c[1].y).to_bits());" in code
    assert "__cgl_p_load_P(((1 as u32) * 10), p)" in code
    _accept(code)


def test_hlsl_matrix_with_tight_columns_is_read_from_words(tmp_path):
    # Vulkan accepts the column stride 12 only with scalarBlockLayout, so the element is 12 words.
    read = "items[id.x].a.x + items[id.x].m[1][2] + determinant(items[id.x].m)"
    code = _hlsl(tmp_path, "float3x3 m; float3 a;", read)
    assert "items: &[u32]" in code
    assert "* 12) + 9) as usize]" in code
    assert "* 12) + 7) as usize]" in code
    _accept(code)


def test_matrix_a_word_buffer_does_not_hold_is_refused(tmp_path):
    with pytest.raises(RustLoweringRefused):
        _hlsl(tmp_path, "double3x3 m; float3 a;", "items[id.x].a.x")


def test_packed_member_of_a_metal_marked_buffer_keeps_its_offset(tmp_path):
    # The alignas needs the metal mark; d is packed, so bands is at byte 12 in MSL and in Rust.
    code = _metal(
        tmp_path,
        "struct alignas(16) T { packed_float3 d; float bands; };",
        "items[i].bands",
    )
    assert "items: &[T]" in code
