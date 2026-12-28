"""Infinities and NaNs among SPIR-V's constants."""

import struct

import pytest

import crosstl
from crosstl.backend.SPIRV.special_floats import special_float_literal
from tests.test_translator.test_memory_views import _results

SOURCE = """
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %words ArrayStride 4
               OpMemberDecorate %B 0 Offset 0
               OpDecorate %B Block
               OpDecorate %b DescriptorSet 0
               OpDecorate %b Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
        %int = OpTypeInt 32 1
      %float = OpTypeFloat 32
      %words = OpTypeRuntimeArray %float
          %B = OpTypeStruct %words
      %ptr_B = OpTypePointer StorageBuffer %B
  %ptr_float = OpTypePointer StorageBuffer %float
          %b = OpVariable %ptr_B StorageBuffer
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
      %int_2 = OpConstant %int 2
        %inf = OpConstant %float 0x1p+128
      %minus = OpConstant %float -0x1p+128
        %nan = OpConstant %float 0x1.8p+128
       %main = OpFunction %void None %fn
      %label = OpLabel
         %p0 = OpAccessChain %ptr_float %b %int_0 %int_0
         %p1 = OpAccessChain %ptr_float %b %int_0 %int_1
         %p2 = OpAccessChain %ptr_float %b %int_0 %int_2
               OpStore %p0 %inf
               OpStore %p1 %minus
               OpStore %p2 %nan
               OpReturn
               OpFunctionEnd
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "slang", "wgsl"])
def test_infinities_and_nans_keep_their_values(tmp_path, target):
    # The reader of the test's helper takes SPIR-V assembly by its header.
    source = "; SPIR-V\n; Version: 1.3\n" + SOURCE
    [words] = _results(tmp_path, target, source, ".spvasm", [[0, 0, 0]])
    assert words[:2] == [0x7F800000, 0xFF800000]
    nan = struct.unpack("<f", struct.pack("<I", words[2]))[0]
    assert nan != nan


def test_metal_names_them(tmp_path):
    path = tmp_path / "shader.spvasm"
    path.write_text(SOURCE)
    metal = crosstl.translate(str(path), "metal", format_output=False)
    assert " = INFINITY;" in metal and " = -INFINITY;" in metal and " = NAN;" in metal


def test_opencl_names_them(tmp_path):
    path = tmp_path / "shader.spvasm"
    path.write_text(SOURCE)
    opencl = crosstl.translate(str(path), "opencl", format_output=False)
    for text in (" = INFINITY;", "-INFINITY", " = NAN;"):
        assert text in opencl


@pytest.mark.parametrize(
    "type_name,text,expected",
    [
        ("float", "0x1.8p+127", None),
        ("float", "-0x1.8p+128", "asfloat(0xffc00000u)"),
        ("float", "0x1.800002p+128", "asfloat(0x7fc00001u)"),
        ("half", "-0x1p+16", "half(-INFINITY)"),
        ("half", "0x1.8p+16", "half(NAN)"),
        ("double", "-0x1p+1024", "-1e+309"),
        ("double", "0x1.8p+1024", "double(NAN)"),
    ],
)
def test_the_name_of_each_special_value(type_name, text, expected):
    assert special_float_literal(type_name, text) == expected
