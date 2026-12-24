"""Overloads whose buffers have one storage type in HLSL.

HLSL output stores ``bfloat16_t`` and ``float16`` elements as ``uint16_t``. Overloads that took buffers of two of these
types ended up with the same parameters and were refused.
"""

import shutil

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool

SOURCE = """shader StorageOverloads {{
    RWStructuredBuffer<{real}> real_values;
    RWStructuredBuffer<uint16_t> integer_values;
    RWStructuredBuffer<float> results;
    float read_value(RWStructuredBuffer<{real}> values, int i) {{ return float(values[i]); }}
    float read_value(RWStructuredBuffer<uint16_t> values, int i) {{ return float(values[i]); }}
    float twice(RWStructuredBuffer<{real}> values) {{ return read_value(values, 0) * 2.0; }}
    float twice(RWStructuredBuffer<uint16_t> values) {{ return read_value(values, 0) * 2.0; }}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {{
            results[0] = read_value(real_values, 0);
            results[1] = read_value(integer_values, 0);
            results[2] = twice(real_values);
            results[3] = twice(integer_values);
        }}
    }}
}}
"""


@pytest.mark.parametrize(
    ("real", "word", "integer"),
    [("bfloat16_t", 0x3F80, 16256.0), ("float16", 0x3C00, 15360.0)],
)
def test_each_overload_reads_its_own_element_type(tmp_path, real, word, integer):
    path = tmp_path / "program.cgl"
    path.write_text(SOURCE.format(real=real), encoding="utf-8")
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    for name in ("read_value", "twice"):
        assert code.count(f"float {name}_RWStructuredBuffer_uint16_t") == 2, code
        assert code.count(f"float {name}_RWStructuredBuffer_{real}") == 2, code
    if shutil.which("dxc") is None:
        return
    shader, binary = tmp_path / "program.hlsl", tmp_path / "program.spv"
    shader.write_text(code, encoding="utf-8")
    command = ["dxc", "-T", "cs_6_2", "-enable-16bit-types", "-E", "CSMain", "-spirv"]
    run_tool([*command, "-fspv-target-env=vulkan1.1", str(shader), "-Fo", str(binary)])
    buffers = [("H", [word] * 2), ("H", [word] * 2), ("f", [0.0] * 4)]
    result = run_compute(tmp_path, binary, buffers)[2]
    assert result == [1.0, integer, 2.0, 2.0 * integer]
