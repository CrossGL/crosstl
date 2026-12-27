"""OpenGL bindings of ``cbuffer`` blocks next to ``ConstantBuffer<T>`` variables, and zeros of arrays of arrays."""

import re

import pytest

import crosstl

STRUCT = "struct Q { float4 a; };\n"
BLOCK = re.compile(r"binding = (\d+)\) uniform (\w+)")


def translate(tmp_path, source, backend="opengl"):
    path = tmp_path / "shader.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_blocks_without_registers_get_bindings_of_their_own(tmp_path, backend):
    source = STRUCT + (
        "cbuffer C { float4 x; };\nConstantBuffer<Q> first;\nConstantBuffer<Q> second;\ncbuffer D { float4 w; };\n"
        "float4 main() : SV_Target { return x + first.a + w + second.a; }\n"
    )
    bindings = [
        int(number) for number, _ in BLOCK.findall(translate(tmp_path, source, backend))
    ]
    assert sorted(bindings) == [0, 1, 2, 3]


def test_blocks_keep_their_registers(tmp_path):
    source = STRUCT + (
        "cbuffer C { float4 x; };\nConstantBuffer<Q> first;\ncbuffer E : register(b0) { float4 e; };\n"
        "ConstantBuffer<Q> second : register(b1);\n"
        "float4 main() : SV_Target { return x + first.a + e + second.a; }\n"
    )
    bindings = {
        name: int(number) for number, name in BLOCK.findall(translate(tmp_path, source))
    }
    assert bindings["E"] == 0
    assert bindings["Q_second"] == 1
    assert sorted(bindings.values()) == [0, 1, 2, 3]


def test_the_zero_of_an_array_of_arrays_fills_each_array(tmp_path):
    source = (
        "float4 main(float4 u : U) : SV_Target {\n"
        "float z[2][3] = (float[2][3])0; z[1][2] += u.x; z = (float[2][3])0; return z[1][2]; }\n"
    )
    zeros = "float[3](0.0, 0.0, 0.0)"
    assert translate(tmp_path, source).count(f"float[2][3]({zeros}, {zeros})") == 2
