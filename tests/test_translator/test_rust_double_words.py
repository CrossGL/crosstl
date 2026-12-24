"""GLSL's ``packDouble2x32`` and ``unpackDouble2x32`` in Rust output (GLSL 4.60 section 8.4)."""

import struct

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, lowering

PROGRAM = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Doubles { double d[]; };
layout(std430, binding = 1) buffer Words { uvec2 w[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i > 0u) { return; }
    w[i] = unpackDouble2x32(d[i]);
    d[i + 1u] = packDouble2x32(w[i] ^ uvec2(1u, 0x80000000u));
}
"""


def translate(tmp_path):
    path = tmp_path / "words.comp"
    path.write_text(PROGRAM)
    return crosstl.translate(str(path), backend="rust", format_output=False)


def test_rust_reinterprets_the_words_of_a_double(tmp_path):
    code = translate(tmp_path)
    assert "= __cgl_unpack_double_2x32(" in code
    assert "= __cgl_pack_double_2x32(" in code
    assert code.count("OpBitcast typeof*{result} %source") == 2
    # A u64 would need the Int64 capability.
    assert "u64" not in code


@pytest.mark.skipif(not lowering.can_lower("rust"), reason="rust-gpu is not installed")
def test_the_words_run(tmp_path):
    assembly = execution.as_spirv("rust", translate(tmp_path))
    assert "OpCapability Int64\n" not in assembly
    (tmp_path / "words.spvasm").write_text(assembly)
    binary = tmp_path / "words.spv"
    run_tool(["spirv-as", str(tmp_path / "words.spvasm"), "-o", str(binary)])
    value = 1.2345678901234567
    doubles, words = run_compute(
        tmp_path, binary, [("d", [value, 0.0]), ("I", [0, 0, 0, 0])]
    )
    low, high = struct.unpack("<2I", struct.pack("<d", value))
    assert words[:2] == [low, high]
    assert struct.pack("<d", doubles[1]) == struct.pack("<2I", low ^ 1, high ^ 2**31)
