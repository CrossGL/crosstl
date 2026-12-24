"""Slang output places the members of a marked storage buffer at the offsets its MSL source gives.

Slang's scalar data layout is the layout of an HLSL structured buffer, so an HLSL buffer keeps its struct, and a Metal
buffer that differs, such as one with a member after a ``float3``, is read and written as 32-bit words.
"""

from __future__ import annotations

import re
import shutil
import subprocess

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


def _slang(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="slang", format_output=False)


def _metal(tmp_path, declaration, body):
    source = METAL.format(declaration=declaration, body=body)
    return _slang(tmp_path, "shader.metal", source)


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
        ("struct T { float3x3 m; float a; };", "items[i].a", (16, 12)),
    ],
)
def test_metal_members_are_read_at_their_msl_offsets(tmp_path, declaration, read, word):
    code = _metal(tmp_path, declaration, f"outp[i] = {read};")
    assert "RWStructuredBuffer<uint> items" in code
    assert _words(code) == [word]


def test_metal_member_is_written_at_its_msl_offset(tmp_path):
    code = _metal(tmp_path, LIGHT, "items[i].bands = 2.0; outp[i] = 0.0;")
    assert _words(code) == [(12, 4)]
    assert "= asuint(2.0);" in code


def test_misplaced_value_without_word_form_is_refused(tmp_path):
    # MSL bool takes one byte, a structured buffer's takes four.
    with pytest.raises(StructuredLayoutUnsupportedError, match="boolean"):
        _metal(
            tmp_path,
            "struct T { float3 a; bool b; float c; };",
            "outp[i] = items[i].c;",
        )


def test_metal_layout_slang_already_gives_keeps_the_struct(tmp_path):
    code = _metal(
        tmp_path,
        "struct T { float4 a; float2 b; float2 c; };",
        "outp[i] = items[i].c.y;",
    )
    assert "RWStructuredBuffer<T> items" in code


@pytest.mark.parametrize(
    "members, read, element",
    [
        ("float a; float3 b;", "items[id.x].b.y", "T"),
        ("float3 a; float4 b;", "items[id.x].b.y", "T"),
        ("float a;", "items[id.x].y", "float3"),
        ("float3x3 m; float a;", "items[id.x].a", "T"),
    ],
)
def test_hlsl_buffer_keeps_its_element_type(tmp_path, members, read, element):
    source = HLSL.format(members=members, read=read, element=element)
    code = _slang(tmp_path, "shader.hlsl", source)
    assert f"StructuredBuffer<{element}, ScalarDataLayout> items" in code
    assert _words(code) == []


def test_slangc_compiles_a_whole_struct_read_and_write(tmp_path):
    slangc = shutil.which("slangc")
    if slangc is None:
        pytest.skip("slangc is not installed")
    code = _metal(
        tmp_path,
        "struct In { float3 n; uint id; }; struct T { float3 a; float b; In c[2]; float3x3 m; };",
        "T t = items[i]; outp[i] = t.b + t.c[1].n.z; t.b = 1.0; items[i].c[0] = t.c[1];",
    )
    shader = tmp_path / "words.slang"
    shader.write_text(code, encoding="utf-8")
    command = [slangc, str(shader), "-target", "spirv", "-entry", "probe"]
    command += ["-stage", "compute", "-o", str(tmp_path / "words.spv")]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
