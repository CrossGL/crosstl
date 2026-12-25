"""SPIR-V output of the length of one buffer of an array, and of module-scope bfloat16 constants."""

import re
import shutil
import subprocess

import pytest

import crosstl

SHADER = """
shader Probe {
    struct Fixed { float v[4]; };
    StructuredBuffer<float> bufs[2];
    RWStructuredBuffer<Fixed> fixeds;
    RWStructuredBuffer<float> outp;
    %s
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {
            float grid[2][3];
            outp[0] = %s;
        }
    }
}
"""


def _translate(tmp_path, declaration, value):
    path = tmp_path / "probe.cgl"
    path.write_text(SHADER % (declaration, value))
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        assembly, module = tmp_path / "out.spvasm", tmp_path / "out.spv"
        assembly.write_text(code)
        for command in (
            ["spirv-as", str(assembly), "-o", str(module)],
            ["spirv-val", str(module)],
        ):
            result = subprocess.run(command, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr + code
    return code


def test_length_of_a_buffer_array_element_is_its_array_length(tmp_path):
    code = _translate(tmp_path, "", "float(bufs[1].length())")
    length = re.search(r"OpArrayLength %\d+ (%\d+) 0", code)
    assert length, code
    assert f"{length[1]} = OpAccessChain " in code


@pytest.mark.parametrize(
    "value, size", [("fixeds[1].v.length()", 4), ("grid[1].length()", 3)]
)
def test_length_of_a_sized_array_is_a_constant(tmp_path, value, size):
    code = _translate(tmp_path, "", f"float({value})")
    assert "OpArrayLength" not in code
    assert re.search(rf"= OpConstant %\d+ {size}\b", code)


@pytest.mark.parametrize("keyword", ["const", "constant"])
@pytest.mark.parametrize(
    "value, bits",
    [
        # 2**24 + 2**16 + 1 is just above the middle of two bfloat16 values, and float drops the 1.
        ("bfloat(16842753u)", 0x4B81),
        ("bfloat(16842752u)", 0x4B80),
        ("bfloat(-3)", 0xC040),
        ("bfloat(0.3)", 0x3E9A),
        ("bfloat(bfloat(1))", 0x3F80),
    ],
)
def test_bfloat16_conversions_are_folded_at_module_scope(
    tmp_path, keyword, value, bits
):
    code = _translate(tmp_path, f"{keyword} bfloat16 value = {value};", "float(value)")
    assert re.search(rf"= OpConstant %\d+ {bits}\b", code), code
    globals_ = code[: code.index("OpFunction ")]
    assert "OpConvert" not in globals_ and "OpBitcast" not in globals_
