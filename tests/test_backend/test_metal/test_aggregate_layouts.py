"""``sizeof`` of the structures that C-style Metal headers declare."""

import re

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import (
    MetalPreprocessor,
    MetalStaticAssertionError,
)


def _source(declarations, size):
    return f"""
#include <metal_stdlib>
using namespace metal;
{declarations}
static_assert(sizeof(B) == {size}, "wrong block size");
kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ out[i] = 1.0f; }}
"""


def _check(declarations, size):
    MetalPreprocessor()._evaluate_static_assertions(_source(declarations, size))


@pytest.mark.parametrize(
    "declarations,size",
    [
        ("typedef struct { half d; uchar q[16]; } B;", 18),
        ("typedef struct Tag { half d; uchar q[16]; } B;", 18),
        ("typedef struct { half d, m; uchar q[(256 - 64) / 12]; uint e; } B;", 24),
        ("typedef union { float f; uchar q[6]; } B;", 8),
        (
            "typedef struct { union { struct { half d; half m; }; half2 dm; }; uchar q[16]; } B;",
            20,
        ),
        ("struct B { union { float f; uint u; }; uchar q[3]; };", 8),
        ("struct B { union { float f; uint2 u; } v[2]; char c; };", 24),
        ("struct B { struct P { uchar a; float b; }; P p[2]; half c; };", 20),
        (
            "typedef struct { half d; uchar q[16]; } A; typedef struct { A a[2]; float f; } B;",
            40,
        ),
        ("typedef struct { /* one; */ float3 v; // two\n float w; } B;", 32),
        ("typedef struct { packed_float3 v; const float w; } B;", 16),
        ("typedef struct { uint a : 4; uint b : 28; } B;", 4),
        ("typedef struct { uint a : 20, b : 20; uint : 0; uchar c : 3; } B;", 12),
        ("struct B { ushort a : 9, : 3, b : 4; ushort c : 1; };", 4),
        (
            "constant constexpr uint N = 5; struct B { half q[N]; uint a : N; uint : 32 - N; float w; };",
            20,
        ),
        (
            "struct B { B(uint x) : a(x), b(1) {} uint a : 4; uint get() const { return a; } uint b : 28; };",
            4,
        ),
        (
            "enum Kind : uchar { K }; enum class Mode { M }; struct B { Kind k; Mode m; Kind t[3]; };",
            12,
        ),
    ],
)
def test_the_size_follows_metal_layout(declarations, size):
    _check(declarations, size)

    with pytest.raises(MetalStaticAssertionError, match=f"{size} == {size + 1}"):
        _check(declarations, size + 1)


@pytest.mark.parametrize(
    "declarations",
    [
        "typedef struct { alignas(16) float a; } B;",
        "typedef struct { uint a : 4; uchar b; } B;",
        "typedef struct { uint a : 4; ushort b : 3; } B;",
        "typedef struct { device float *a; } B;",
        "typedef struct { Unknown a; } B;",
    ],
)
def test_an_unsupported_member_leaves_the_size_unresolved(declarations):
    with pytest.raises(MetalStaticAssertionError, match="could not be evaluated"):
        _check(declarations, 4)


@pytest.mark.parametrize("target", ["metal", "directx"])
def test_alignof_of_a_structure_is_checked(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(
        _source("struct B { float3 a; half b; };", 32).replace(
            "sizeof(B) == 32", "alignof(B) == sizeof(B) / 2"
        )
    )
    crosstl.translate(str(path), target)


def test_a_checked_block_is_translated(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(_source("typedef struct { half d; uchar q[16]; } B;", 18))

    assert "static_assert" not in crosstl.translate(str(path), "directx")


ARRAYS = """
#include <metal_stdlib>
using namespace metal;
struct Nest { float x; int4 y; };
constant uint COUNT = 5;
template <typename T, int N> uint bytes() { return sizeof(T[N]) + alignof(T[N]); }
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  uint two[2] = {7, 9};
  o[0] = uint(sizeof(Nest[2]));
  o[1] = uint(sizeof(float[3]));
  o[2] = sizeof(half3[2][COUNT]);
  o[3] = bytes<short, 7>();
  o[4] = alignof(Nest[4]);
  o[5] = sizeof(two[0]) + two[1];
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "metal", "wgsl"])
def test_array_types_have_a_size_and_an_alignment(tmp_path, target):
    path = tmp_path / "arrays.metal"
    path.write_text(ARRAYS, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert re.search(r"return .*14u? \+ 2u?\)*;", code), code
    for index, value in enumerate(["64", "12", "80", None, "16"]):
        if value is not None:
            assert re.search(rf"\bo\[{index}u?\] = .*\b{value}u?\b", code), code
    assert re.search(r"4u? \+ two\[1u?\]", code), code
