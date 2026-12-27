"""Source types named after a CrossGL keyword, in every language whose compiler accepts the name (#3386)."""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.keyword_type_names import rename_keyword_types

SOURCES = {
    "cu": (
        """struct {w} {{ float a; }};
float g({w} x) {{ return x.a; }}
__global__ void probe(float* outp) {{ {w} t; t.a = 2.0f; {w} arr[2]; arr[0] = t; outp[threadIdx.x] = g(t) + arr[0].a; }}
"""
    ),
    "hip": (
        """#include <hip/hip_runtime.h>
struct {w} {{ float a; }};
float g(const {w}& x) {{ return x.a; }}
__global__ void probe(float* outp) {{ {w} t; t.a = 2.0f; outp[threadIdx.x] = g(t); }}
"""
    ),
    "cl": (
        """typedef struct {{ float a; }} {w};
float g({w} x) {{ return x.a; }}
__kernel void probe(__global float* outp) {{ {w} t; t.a = 2.0f; outp[get_global_id(0)] = g(t); }}
"""
    ),
    "metal": (
        """#include <metal_stdlib>
using namespace metal;
struct {w} {{ float a; }};
float g(thread {w}& x) {{ return x.a; }}
kernel void probe(device float* outp [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    {w} t; t.a = 2.0; outp[i] = g(t);
}}
"""
    ),
    "slang": (
        """struct {w} {{ float a; }};
float g({w} x) {{ return x.a; }}
RWStructuredBuffer<float> outp;
[shader("compute")] [numthreads(1, 1, 1)]
void probe(uint3 i : SV_DispatchThreadID) {{ {w} t; t.a = 2.0; outp[i.x] = g(t); }}
"""
    ),
    "hlsl": (
        """struct {w} {{ float a; }};
float g({w} x) {{ return x.a; }}
RWStructuredBuffer<float> outp;
[numthreads(1, 1, 1)] void probe(uint3 i : SV_DispatchThreadID) {{ {w} t; t.a = 2.0; outp[i.x] = g(t); }}
"""
    ),
    "rs": (
        """#![no_std]
use spirv_std::spirv;
#[derive(Copy, Clone)]
pub struct {w} {{ pub a: f32 }}
fn g(x: {w}) -> f32 {{ x.a }}
#[spirv(compute(threads(1)))]
pub fn probe(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outp: &mut [f32]) {{
    let t = {w} {{ a: 2.0 }};
    outp[0] = g(t);
}}
"""
    ),
}
WORDS = ("let", "hull", "isampler2D", "sample", "mesh", "mat3", "input")


# Rust's ``let`` and HLSL's ``sample`` are keywords of the source language itself.
@pytest.mark.parametrize(
    "suffix, word",
    [
        (suffix, word)
        for suffix in SOURCES
        for word in WORDS
        if (suffix, word) not in {("rs", "let"), ("hlsl", "sample")}
    ],
)
def test_a_type_named_after_a_keyword_translates(tmp_path, suffix, word):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(SOURCES[suffix].format(w=word))
    carried = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert f"struct {word}_ {{" in carried
    assert f"struct {word} {{" not in carried
    # The CrossGL is read again by every other output.
    carrier = tmp_path / "carried.cgl"
    carrier.write_text(carried)
    for source in (path, carrier):
        code = crosstl.translate(str(source), backend="directx", format_output=False)
        assert f"struct {word}_" in code, code


def _translate(tmp_path, source, suffix="metal"):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


def test_members_methods_and_attributes_keep_the_word(tmp_path):
    code = _translate(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
struct sample { float a; };
struct Holder { float sample; };
fragment float4 shade(float4 p [[position]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
    sample v; v.a = 1.0;
    Holder h; h.sample = v.a;
    return t.sample(s, p.xy) * h.sample;
}
""",
    )
    assert "struct sample_ {" in code
    assert "float sample;" in code
    assert "t.sample(s, p.xy)" in code


def test_the_new_name_is_not_one_the_program_uses(tmp_path):
    code = _translate(
        tmp_path,
        """struct hull { float a; };
struct hull_ { float b; };
__global__ void probe(float* outp) { hull t; hull_ u; t.a = 1.0f; u.b = 2.0f; outp[0] = t.a + u.b; }
""",
        "cu",
    )
    assert "struct hull__ {" in code and "struct hull_ {" in code


@pytest.mark.parametrize(
    "tokens",
    [
        # The word names no type here.
        [("FLOAT", "float"), ("IDENTIFIER", "hull"), ("SEMICOLON", ";")],
        [("STRUCT", "struct"), ("IDENTIFIER", "Hull"), ("LBRACE", "{")],
        # The template is CrossGL's vec2<T>.
        [("GREATER_THAN", ">"), ("STRUCT", "struct"), ("IDENTIFIER", "vec2")],
        [("ENUM", "enum"), ("IDENTIFIER", "class"), ("IDENTIFIER", "Mode")],
        # A keyword of the source language is not a name.
        [("STRUCT", "struct"), ("RETURN", "return"), ("LBRACE", "{")],
    ],
)
def test_other_programs_are_returned_as_they_are(tokens):
    assert rename_keyword_types(tokens) is tokens


def test_a_rust_stage_attribute_is_not_a_type():
    tokens = [
        ("HASH", "#"),
        ("LBRACKET", "["),
        ("IDENTIFIER", "spirv"),
        ("LPAREN", "("),
    ]
    tokens += [("IDENTIFIER", "fragment"), ("RPAREN", ")"), ("RBRACKET", "]")]
    tokens += [("STRUCT", "struct"), ("IDENTIFIER", "fragment"), ("LBRACE", "{")]
    assert [text for _kind, text in rename_keyword_types(tokens)] == [
        *("#", "[", "spirv", "(", "fragment", ")", "]"),
        *("struct", "fragment_", "{"),
    ]


def test_a_rust_return_type_is_renamed_and_a_pointer_member_is_not():
    returned = [("STRUCT", "struct"), ("IDENTIFIER", "hull"), ("LBRACE", "{")]
    returned += [("ARROW", "->"), ("IDENTIFIER", "hull"), ("LBRACE", "{")]
    member = [("ARROW", "->"), ("IDENTIFIER", "hull"), ("SEMICOLON", ";")]
    assert [text for _kind, text in rename_keyword_types(returned + member)] == [
        *("struct", "hull_", "{", "->", "hull_", "{", "->", "hull", ";")
    ]
