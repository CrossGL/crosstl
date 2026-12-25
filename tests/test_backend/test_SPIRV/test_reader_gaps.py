"""Constants, composites, block arrays and unknown instructions of a compute module, with the values it computes."""

import pytest

from crosstl import translate
from crosstl.backend.SPIRV.ray_tracing_import import SpirvInstructionUnsupportedError
from tests.test_translator.test_memory_views import _results

HEADER = """
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %words ArrayStride 4
               OpDecorate %block Block
               OpMemberDecorate %block 0 Offset 0
               OpDecorate %data DescriptorSet 0
               OpDecorate %data Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
        %int = OpTypeInt 32 1
       %uint = OpTypeInt 32 0
      %float = OpTypeFloat 32
    %float_2 = OpConstant %float 2
    %float_5 = OpConstant %float 5
         %v2 = OpTypeVector %float 2
         %v4 = OpTypeVector %float 4
         %m2 = OpTypeMatrix %v2 2
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
      %int_2 = OpConstant %int 2
     %uint_3 = OpConstant %uint 3
       %arr3 = OpTypeArray %float %uint_3
       %pair = OpTypeStruct %v2 %arr3
      %unit = OpTypeStruct
      %words = OpTypeRuntimeArray %float
      %block = OpTypeStruct %words
    %pointer = OpTypePointer StorageBuffer %block
    %element = OpTypePointer StorageBuffer %float
  %local_int = OpTypePointer Function %int
       %data = OpVariable %pointer StorageBuffer
"""
MAIN = """
       %main = OpFunction %void None %fn
      %start = OpLabel
"""
END = """
               OpReturn
               OpFunctionEnd
"""


def _stores(*values):
    """Statements that store ``values`` in the first elements of the buffer."""
    return "".join(f"""
      %place{index} = OpAccessChain %element %data %int_0 %int_{index}
               OpStore %place{index} {value}
""" for index, value in enumerate(values))


INSERTS = f"""{HEADER}
   %nothing = OpUndef %pair
      %null = OpConstantNull %m2
{MAIN}
   %first = OpCompositeInsert %pair %float_2 %nothing 0 1
  %second = OpCompositeInsert %pair %float_5 %first 1 2
  %column = OpCompositeInsert %m2 %float_5 %null 1 0
       %a = OpCompositeExtract %float %second 0 1
       %b = OpCompositeExtract %float %second 1 2
       %c = OpCompositeExtract %float %column 1 0
       %d = OpCompositeExtract %float %column 0 0
     %sum = OpFAdd %float %c %d
{_stores("%a", "%b", "%sum")}
{END}"""
NULLS = f"""{HEADER}
  %nullpair = OpConstantNull %pair
  %nullfour = OpConstantNull %v4
{MAIN}
       %a = OpCompositeExtract %float %nullpair 1 1
       %b = OpCompositeExtract %float %nullfour 3
       %c = OpFAdd %float %b %float_5
{_stores("%a", "%b", "%c")}
{END}"""
PARAMETERS = f"""{HEADER}
     %helper = OpTypeFunction %float %pair %unit
   %nothing = OpConstantNull %pair
      %none = OpConstantNull %unit
      %call = OpFunction %float None %helper
        %90 = OpFunctionParameter %pair
        %91 = OpFunctionParameter %unit
        %92 = OpLabel
        %93 = OpCompositeExtract %float %90 0 1
        %94 = OpFAdd %float %93 %float_2
               OpReturnValue %94
               OpFunctionEnd
{MAIN}
         %a = OpFunctionCall %float %call %nothing %none
{_stores("%a", "%float_5", "%float_2")}
{END}"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize(
    "source, expected",
    [
        (INSERTS, [2.0, 5.0, 5.0]),
        (NULLS, [0.0, 0.0, 5.0]),
        (PARAMETERS, [2.0, 5.0, 2.0]),
    ],
    ids=["inserts", "nulls", "parameters"],
)
def test_values(tmp_path, target, source, expected):
    import struct

    (words,) = _results(tmp_path, target, source, ".spvasm", [[1, 1, 1]])
    assert list(struct.unpack("<3f", struct.pack("<3I", *words))) == expected


def test_an_unknown_instruction_with_a_result_is_refused(tmp_path):
    path = tmp_path / "unknown.spvasm"
    unknown = "        %a = OpSubgroupReadInvocationKHR %float %float_2 %uint_3\n"
    path.write_text(f"{HEADER}{MAIN}{unknown}{_stores('%a')}{END}", encoding="utf-8")
    with pytest.raises(SpirvInstructionUnsupportedError, match="ReadInvocationKHR"):
        translate(str(path), backend="vulkan", format_output=False)


def test_debug_information_is_left_out(tmp_path):
    source = HEADER.replace(
        "               OpMemoryModel",
        '               OpExtension "SPV_KHR_non_semantic_info"\n'
        '     %debug = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"\n'
        "               OpMemoryModel",
    )
    line = "     %line = OpExtInst %void %debug DebugNoLine\n"
    path = tmp_path / "debug.spvasm"
    path.write_text(f"{source}{MAIN}{line}{_stores('%float_2')}{END}", encoding="utf-8")
    code = translate(str(path), backend="cgl", format_output=False)
    assert "NonSemantic" not in code and "= 2.0;" in code


def test_a_block_of_an_array_reached_through_two_chains(tmp_path):
    source = HEADER.replace(
        "    %pointer = OpTypePointer StorageBuffer %block",
        "     %blocks = OpTypeArray %block %uint_3\n"
        "    %pointer = OpTypePointer StorageBuffer %blocks\n"
        "     %single = OpTypePointer StorageBuffer %block",
    )
    chains = """
        %one = OpAccessChain %single %data %int_1
      %place = OpAccessChain %element %one %int_0 %int_2
               OpStore %place %float_5
"""
    path = tmp_path / "blocks.spvasm"
    path.write_text(f"{source}{MAIN}{chains}{END}", encoding="utf-8")
    assert "data[1][0].member0[2] = 5.0;" in translate(
        str(path), backend="cgl", format_output=False
    )
    assert "data[1][2] = 5.0" in translate(
        str(path), backend="directx", format_output=False
    )
