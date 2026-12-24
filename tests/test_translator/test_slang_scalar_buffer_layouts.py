"""Slang structured buffers keep the element layout of an HLSL structured buffer for every slangc target.

slangc places a ``RWStructuredBuffer<float3>`` 16 bytes apart in SPIR-V and GLSL, where the HLSL source has a value
every 12 bytes. ``ScalarDataLayout`` states the layout in the declaration, for output and for input.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

HLSL = """struct S { float b; float3 a; };
struct P { float3 a; float b; };
RWStructuredBuffer<float3> v : register(u0);
StructuredBuffer<S> s : register(t1);
RWStructuredBuffer<float> o : register(u2);
StructuredBuffer<P> p : register(t3);
float get(RWStructuredBuffer<float3> q, uint i) { return q[i].y; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { v[id.x] = s[id.x].a; o[id.x] = get(v, id.x) + p[1].b; }
"""

SLANG = """RWStructuredBuffer<float3, {layout}> v;
float get(RWStructuredBuffer<float3, {layout}> q, uint i) {{ return q[i].y; }}
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ v[id.x] = get(v, id.x); }}
"""


def _translate(tmp_path, name, source, backend):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_only_buffers_that_std430_places_differently_name_the_layout(tmp_path):
    code = _translate(tmp_path, "tight.hlsl", HLSL, "slang")
    assert "RWStructuredBuffer<float3, ScalarDataLayout> v" in code
    assert "StructuredBuffer<S, ScalarDataLayout> s" in code
    assert "get(RWStructuredBuffer<float3, ScalarDataLayout> q" in code
    assert "RWStructuredBuffer<float> o" in code
    assert "StructuredBuffer<P> p" in code


@pytest.mark.parametrize(
    "declaration, expected",
    [
        (
            "AppendStructuredBuffer<float3> b : register(u0);",
            "AppendStructuredBuffer<float3, ScalarDataLayout> b",
        ),
        (
            "RWStructuredBuffer<float3> b[2] : register(u0);",
            "RWStructuredBuffer<float3, ScalarDataLayout> b[2]",
        ),
        (
            "RasterizerOrderedStructuredBuffer<float3> b : register(u0);",
            "RasterizerOrderedStructuredBuffer<float3, ScalarDataLayout> b",
        ),
    ],
)
def test_other_structured_buffers(tmp_path, declaration, expected):
    source = f"{declaration}\nfloat4 main() : SV_Target {{ return 0.0; }}\n"
    assert expected in _translate(tmp_path, "shader.frag.hlsl", source, "slang")


@pytest.mark.skipif(shutil.which("slangc") is None, reason="slangc is not installed")
def test_slangc_gives_the_hlsl_strides(tmp_path):
    path = tmp_path / "tight.slang"
    path.write_text(_translate(tmp_path, "tight.hlsl", HLSL, "slang"), encoding="utf-8")
    result = subprocess.run(
        ["slangc", str(path), "-target", "spirv-asm", "-entry", "main"]
        + ["-stage", "compute"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    strides = re.findall(r"%_runtimearr_\w+ ArrayStride (\d+)", result.stdout)
    assert sorted(map(int, strides)) == [4, 12, 16, 16]


def test_scalar_layout_is_read_as_the_hlsl_layout(tmp_path):
    source = SLANG.format(layout="ScalarDataLayout")
    code = _translate(tmp_path, "in.slang", source, "crossgl")
    assert "RWStructuredBuffer<float3> v @buffer_layout(hlsl_structured)" in code
    assert "@ buffer_layout(hlsl_structured) RWStructuredBuffer<float3> q" in code
    again = _translate(tmp_path, "in.slang", source, "slang")
    assert "RWStructuredBuffer<float3, ScalarDataLayout> v" in again


@pytest.mark.parametrize("layout", ["Std430DataLayout", "DefaultDataLayout"])
def test_std430_layout_is_the_default_layout(tmp_path, layout):
    code = _translate(tmp_path, "in.slang", SLANG.format(layout=layout), "crossgl")
    assert "RWStructuredBuffer<float3> v" in code
    assert "DataLayout" not in code and "buffer_layout" not in code


def test_other_layouts_are_refused(tmp_path):
    source = SLANG.format(layout="Std140DataLayout")
    with pytest.raises(Exception, match="'v' has the layout 'Std140DataLayout'"):
        _translate(tmp_path, "in.slang", source, "crossgl")
