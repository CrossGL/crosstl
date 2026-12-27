"""A read-only and a written buffer at one binding number of a CrossGL program are ``t`` and ``u`` registers in HLSL."""

import pytest

from crosstl import translate

PROGRAM = """
shader Copy {
    StructuredBuffer<%s> source @ binding(0);
    RWStructuredBuffer<uint> result @ binding(0);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main(uint3 id @ gl_GlobalInvocationID) {
            buffer_store(result, id.x, asuint(buffer_load(source, id.x)));
        }
    }
}
"""


@pytest.mark.parametrize("element", ["uint", "float"])
def test_hlsl_keeps_both_registers(tmp_path, element):
    path = tmp_path / "copy.cgl"
    path.write_text(PROGRAM % element, encoding="utf-8")
    code = translate(str(path), backend="directx", format_output=False)
    assert f"StructuredBuffer<{element}> source : register(t0" in code
    assert "RWStructuredBuffer<uint> result : register(u0" in code


def test_two_written_buffers_stay_one_memory(tmp_path):
    path = tmp_path / "copy.cgl"
    path.write_text(
        (PROGRAM % "float").replace("    StructuredBuffer", "    RWStructuredBuffer"),
        encoding="utf-8",
    )
    code = translate(str(path), backend="directx", format_output=False)
    assert code.count("register(u0") == 1
