"""CUDA and HIP output place the members of a marked storage buffer at the offsets its MSL or HLSL source gives.

CUDA's ``float3`` takes 12 bytes with 4-byte alignment and its ``float4`` is aligned to 16 bytes, so a struct declared
unchanged differs from MSL after a ``float3`` and from HLSL before a ``float2`` or ``float4``. Such a buffer is read and
written as 32-bit words; one whose layout CUDA already gives keeps its struct.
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
{declaration}
kernel void probe(device T* items [[buffer(0)]], device float* outp [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {{ {body} }}
"""
HLSL = """struct T {{ {members} }};
StructuredBuffer<{element}> items : register(t0);
RWStructuredBuffer<float> outp : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ outp[id.x] = {read}; }}
"""
LIGHT = "struct T { float3 direction; float bands; float4 tint; };"

pytestmark = pytest.mark.parametrize("backend", ["cuda", "hip"])


def _translate(tmp_path, backend, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _metal(tmp_path, backend, declaration, body):
    source = METAL.format(declaration=declaration, body=body)
    return _translate(tmp_path, backend, "shader.metal", source)


def _hlsl(tmp_path, backend, members, read, element="T"):
    source = HLSL.format(members=members, read=read, element=element)
    return _translate(tmp_path, backend, "shader.hlsl", source)


def _words(code):
    """The ``(stride, offset)`` of each access to a word of ``items``."""
    return [
        (int(stride), int(offset))
        for stride, offset in re.findall(r"items\[.*?\* (\d+)u\) \+ (\d+)u\)\]", code)
    ]


@pytest.mark.parametrize(
    "declaration, read, word",
    [
        (LIGHT, "items[i].bands", (12, 4)),
        (LIGHT, "items[i].tint.x", (12, 8)),
        ("struct alignas(16) T { float a; float b; };", "items[i].b", (4, 1)),
        ("typedef float3 T;", "items[i].y", (4, 1)),
        # A Metal matrix column of three rows takes 16 bytes, CUDA's float3x3 is nine floats.
        ("struct T { float3x3 m; float a; };", "items[i].a", (16, 12)),
    ],
)
def test_metal_members_are_read_at_their_msl_offsets(
    tmp_path, backend, declaration, read, word
):
    code = _metal(tmp_path, backend, declaration, f"outp[i] = {read};")
    assert ("uint* items" if backend == "cuda" else "unsigned int* items") in code
    assert _words(code) == [word]


def test_metal_member_is_written_at_its_msl_offset(tmp_path, backend):
    code = _metal(tmp_path, backend, LIGHT, "items[i].bands = 2.0; outp[i] = 0.0;")
    assert _words(code) == [(12, 4)]
    assert "= __float_as_uint(2.0f);" in code


@pytest.mark.parametrize(
    "members, read, word",
    [
        ("float3 a; float4 b;", "items[id.x].b.y", (7, 4)),
        ("float a; float2 b;", "items[id.x].b.y", (3, 2)),
        # An HLSL bool takes four bytes, a CUDA one takes one.
        ("bool a; bool b;", "items[id.x].b ? 1.0 : 0.0", (2, 1)),
    ],
)
def test_hlsl_members_are_read_at_their_hlsl_offsets(
    tmp_path, backend, members, read, word
):
    assert _words(_hlsl(tmp_path, backend, members, read)) == [word]


@pytest.mark.parametrize(
    "members, read, element",
    [
        ("float a; float3 b;", "items[id.x].b.y", "T"),
        ("float3 a; float b;", "items[id.x].b", "T"),
        ("float a;", "items[id.x].y", "float3"),
        ("float3x3 m; float a;", "items[id.x].a", "T"),
    ],
)
def test_layout_cuda_already_gives_keeps_the_element_type(
    tmp_path, backend, members, read, element
):
    code = _hlsl(tmp_path, backend, members, read, element)
    assert f"const {element}* items" in code
    assert _words(code) == []


def test_misplaced_matrix_is_read_from_words(tmp_path, backend):
    # float4 b is at byte 40 in HLSL and at 48 in CUDA; column 2 of m starts at word 6 of the 14 words.
    members = "float3x3 m; float a; float4 b;"
    code = _hlsl(tmp_path, backend, members, "items[id.x].m[1][2] + items[id.x].b.x")
    assert "* 14u) + 7u)" in code.replace("(14u)", "14u")
    assert "+ 10u)" in code


def test_misplaced_value_without_word_form_is_refused(tmp_path, backend):
    # A double does not fit in one word.
    with pytest.raises(StructuredLayoutUnsupportedError, match="CUDA and HIP"):
        _hlsl(tmp_path, backend, "double3x3 m; float a; float4 b;", "items[id.x].b.x")
