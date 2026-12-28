"""Binary SPIR-V modules: the assembly they become, and translations that start from them."""

import shutil
import struct
import subprocess

import pytest

from crosstl import translate
from crosstl.backend.SPIRV.binary_module import (
    SpirvBinaryError,
    assembly_from_binary,
    is_binary_module,
)

MAGIC = 0x07230203
SOURCE = """
OpCapability Shader
OpCapability Int64
OpCapability Float64
OpCapability Float16
%1 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %4 "main"
OpExecutionMode %4 LocalSize 4 1 1
OpName %4 "main"
OpName %30 "values"
OpDecorate %28 ArrayStride 4
OpDecorate %29 Block
OpMemberDecorate %29 0 Offset 0
OpDecorate %30 DescriptorSet 0
OpDecorate %30 Binding 2
%2 = OpTypeVoid
%3 = OpTypeFunction %2
%5 = OpTypeInt 32 0
%6 = OpTypeInt 32 1
%7 = OpTypeInt 64 1
%8 = OpTypeFloat 32
%9 = OpTypeFloat 64
%10 = OpTypeFloat 16
%11 = OpConstant %5 4294967295
%12 = OpConstant %6 -7
%13 = OpConstant %7 -5000000000
%14 = OpConstant %8 0.1
%15 = OpConstant %8 -0x1p+128
%16 = OpConstant %8 0x1.8p+128
%17 = OpConstant %9 1e-300
%18 = OpConstant %10 1.5
%19 = OpSpecConstantOp %5 IAdd %11 %11
%20 = OpConstant %6 0
%21 = OpConstant %8 4
%28 = OpTypeRuntimeArray %8
%29 = OpTypeStruct %28
%31 = OpTypePointer StorageBuffer %29
%30 = OpVariable %31 StorageBuffer
%32 = OpTypePointer StorageBuffer %8
%4 = OpFunction %2 None %3
%40 = OpLabel
%41 = OpAccessChain %32 %30 %20 %20
%42 = OpLoad %8 %41 Aligned|NonPrivatePointer 4
%43 = OpExtInst %8 %1 FMax %42 %21
OpSelectionMerge %50 None
OpSwitch %12 %50 -7 %51 3 %51
%51 = OpLabel
OpStore %41 %43
OpBranch %50
%50 = OpLabel
OpReturn
OpFunctionEnd
"""


def _words(*words, order="<"):
    return struct.pack(f"{order}{len(words)}I", *words)


def _assembled(tmp_path, source):
    if shutil.which("spirv-as") is None:
        pytest.skip("spirv-as is not installed")
    text, binary = tmp_path / "shader.spvasm", tmp_path / "shader.spv"
    text.write_text(source, encoding="utf-8")
    subprocess.run(
        ["spirv-as", "--preserve-numeric-ids", str(text), "-o", str(binary)],
        check=True,
    )
    return binary


def _lines(text):
    return [line for line in text.splitlines() if line and not line.startswith(";")]


@pytest.mark.parametrize("order", ["<", ">"])
def test_a_module_by_hand_in_either_byte_order(order):
    name = struct.unpack("<2I", b"main\0\0\0\0")
    data = _words(
        *(MAGIC, 0x00010500, 0, 9, 0),
        *(2 << 16 | 17, 1),
        *(3 << 16 | 14, 0, 1),
        *(4 << 16 | 5, 4, *name),
        *(4 << 16 | 21, 5, 32, 1),
        *(4 << 16 | 43, 5, 6, 0xFFFFFFFE),
        order=order,
    )

    assert is_binary_module(data)
    text = assembly_from_binary(data)
    assert "; Version: 1.5" in text
    assert _lines(text) == [
        "OpCapability Shader",
        "OpMemoryModel Logical GLSL450",
        'OpName %4 "main"',
        "%5 = OpTypeInt 32 1",
        "%6 = OpConstant %5 -2",
    ]


def test_a_module_reads_back_as_its_assembly(tmp_path):
    binary = _assembled(tmp_path, SOURCE)

    assert _lines(assembly_from_binary(binary.read_bytes())) == _lines(SOURCE)


@pytest.mark.parametrize("target", ["cgl", "metal", "directx", "vulkan", "wgsl"])
@pytest.mark.parametrize("suffix", [".spv", ".spirv"])
def test_a_binary_module_translates_as_its_assembly(tmp_path, target, suffix):
    source = SOURCE
    for number in (13, 17, 18):
        # Types that not every target has.
        source = "\n".join(
            line for line in source.splitlines() if not line.startswith(f"%{number} ")
        )
    binary = _assembled(tmp_path, source)
    named = tmp_path / f"module{suffix}"
    named.write_bytes(binary.read_bytes())

    assert translate(str(named), backend=target, format_output=False) == translate(
        str(tmp_path / "shader.spvasm"), backend=target, format_output=False
    )


@pytest.mark.parametrize(
    "words, reason",
    [
        ((MAGIC, 0x00010000, 0), "a header of 5 words"),
        ((MAGIC, 0x00010000, 0, 5, 0, 3 << 16 | 17, 1), "ends inside an instruction"),
        ((MAGIC, 0x00010000, 0, 5, 0, 1 << 16 | 17), "ends before its last operand"),
        ((MAGIC, 0x00010000, 0, 5, 0, 1 << 16 | 0xFFFF), "opcode 65535"),
        ((MAGIC, 0x00010000, 0, 5, 0, 2 << 16 | 17, 0xFFFF), "the Capability 65535"),
        ((MAGIC, 0x00010000, 0, 5, 0, 3 << 16 | 17, 1, 1), "more operands"),
        ((1, 2, 3, 4, 5), "magic number"),
    ],
)
def test_a_broken_module_is_refused(tmp_path, words, reason):
    path = tmp_path / "shader.spv"
    path.write_bytes(_words(*words))

    with pytest.raises(SpirvBinaryError, match=reason):
        translate(str(path), backend="cgl", format_output=False)


def test_assembly_text_in_a_spv_file_is_read_as_text(tmp_path):
    path = tmp_path / "shader.spv"
    path.write_text(
        "OpCapability Shader\nOpMemoryModel Logical GLSL450\n"
        'OpEntryPoint GLCompute %main "main"\nOpExecutionMode %main LocalSize 1 1 1\n'
        "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n%main = OpFunction %void None %fn\n"
        "%entry = OpLabel\nOpReturn\nOpFunctionEnd\n",
        encoding="utf-8",
    )

    assert "compute" in translate(str(path), backend="cgl", format_output=False)
