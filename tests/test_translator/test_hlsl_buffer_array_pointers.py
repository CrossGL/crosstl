"""Pointers to an element of a buffer array, such as ``rws[1]``, in HLSL output.

``helper(rws[1])`` passes the second buffer. HLSL output passed the whole array with the index as an element offset,
which DXC rejects, and a local pointer to ``rws[k]`` did the same.
"""

import shutil

import pytest

import crosstl
from crosstl.translator.codegen.directx_values import (
    DirectXResourcePointerParameterError,
)
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool

SOURCE = """shader Probe {{
    RWStructuredBuffer<float> rws[2];
    RWStructuredBuffer<uint> pick;
    RWStructuredBuffer<float> outp;
    float sum(buffer float* v, uint n) {{
        float s = 0.0;
        for (uint i = 0u; i < n; i++) {{ s += v[i]; }}
        return s;
    }}
    float pair(buffer float* v) {{ return sum(v, 2u); }}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {{
            uint k = pick[0];
{body}
        }}
    }}
}}
"""
DYNAMIC = """
            outp[0] = pair(rws[k] + 1);
            buffer float* p = rws[k];
            k = 1u - k;
            outp[1] = p[1] + sum(p, 1u);
"""
CONSTANT = """
            outp[0] = pair(rws[1]);
            outp[1] = pair(&rws[0][1]);
            buffer float* p = rws[1] + 1;
            p += 1;
            outp[2] = p[1] + pair(p);
            outp[3] = pair(outp);
"""


def _translate(tmp_path, body):
    path = tmp_path / "program.cgl"
    path.write_text(SOURCE.format(body=body), encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def _compile(tmp_path, code):
    shader, binary = tmp_path / "program.hlsl", tmp_path / "program.spv"
    shader.write_text(code, encoding="utf-8")
    command = ["dxc", "-T", "cs_6_2", "-E", "CSMain", "-spirv"]
    command += ["-fspv-target-env=vulkan1.1", "-fspv-flatten-resource-arrays", "-O3"]
    run_tool([*command, str(shader), "-Fo", str(binary)])
    return binary


def test_a_buffer_array_element_is_a_buffer(tmp_path):
    code = _translate(tmp_path, CONSTANT)
    assert "pair(rws[1], int64_t(0))" in code, code
    assert "pair(rws[0], int64_t(1))" in code, code
    if shutil.which("dxc") is None:
        return
    binary = _compile(tmp_path, code)
    low, high = [1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]
    buffers = [("f", low), ("f", high), ("I", [0]), ("f", [0.0] * 4)]
    result = run_compute(tmp_path, binary, buffers)[3]
    assert result == [30.0, 5.0, 40.0 + 70.0, 35.0]


def test_a_pointer_keeps_the_buffer_it_was_given(tmp_path):
    code = _translate(tmp_path, DYNAMIC)
    assert "pair(rws[k], int64_t(1))" in code, code
    declaration = code.index("uint p_buffer = uint(k);")
    assert declaration < code.index("k = (1u - k);"), code
    assert "sum(rws[p_buffer], int64_t(p_offset), 1u)" in code, code
    if shutil.which("dxc") is not None:
        shader = tmp_path / "dynamic.hlsl"
        shader.write_text(code, encoding="utf-8")
        output = str(tmp_path / "dynamic.dxil")
        run_tool(["dxc", "-T", "cs_6_2", "-E", "CSMain", str(shader), "-Fo", output])


@pytest.mark.parametrize(
    "body",
    [
        "            buffer float* p = rws[0];\n            p = rws[k];\n            outp[0] = p[0];",
        "            outp[0] = pair(rws);",
    ],
    ids=["reassigned", "whole-array"],
)
def test_an_unproven_buffer_is_refused(tmp_path, body):
    with pytest.raises(DirectXResourcePointerParameterError):
        _translate(tmp_path, body)
