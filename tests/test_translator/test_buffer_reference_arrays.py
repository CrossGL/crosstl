"""An array behind a buffer reference is copied element by element where the address is explicit."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 1) in;
layout(buffer_reference, std430) buffer Block { float head; float values[3]; };
layout(set = 0, binding = 0) buffer Addresses { uint64_t address; float total; };
void main() {
    Block block = Block(address);
    float copy[3];
    copy = block.values;
    copy[1] += 2.0;
    block.values = copy;
    total = copy[1];
}
"""


def test_the_copies_are_valid_spirv(tmp_path):
    path = tmp_path / "copy.comp"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        pytest.skip("needs spirv-as and spirv-val")
    assembly, module = tmp_path / "out.spvasm", tmp_path / "out.spv"
    assembly.write_text(code, encoding="utf-8")
    environment = ["--target-env", "vulkan1.1"]
    subprocess.run(
        ["spirv-as", *environment, str(assembly), "-o", str(module)], check=True
    )
    subprocess.run(["spirv-val", *environment, str(module)], check=True)


def test_slang_copies_each_element(tmp_path):
    path = tmp_path / "copy.comp"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), backend="slang", format_output=False)
    for index in range(3):
        assert f"copy[{index}] = " in code
