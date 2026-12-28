"""A branch from a switch to the merge block of the loop around it (SPIR-V 1.6, section 2.11.2) leaves both."""

import re
import shutil
import subprocess

import pytest

from crosstl import translate
from tests.test_translator.test_memory_views import _results

# The loop adds 1 for a 0 and 10 for a 1, and stops at a 2, or at a 5 that follows a 1, after it has added 1000.
MODULE = """
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %array ArrayStride 4
               OpDecorate %block Block
               OpMemberDecorate %block 0 Offset 0
               OpDecorate %data DescriptorSet 0
               OpDecorate %data Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
        %int = OpTypeInt 32 1
       %bool = OpTypeBool
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
      %int_7 = OpConstant %int 7
     %int_10 = OpConstant %int 10
   %int_1000 = OpConstant %int 1000
      %array = OpTypeRuntimeArray %int
      %block = OpTypeStruct %array
    %pointer = OpTypePointer StorageBuffer %block
    %element = OpTypePointer StorageBuffer %int
       %data = OpVariable %pointer StorageBuffer
       %main = OpFunction %void None %fn
      %start = OpLabel
               OpBranch %head
       %head = OpLabel
          %i = OpPhi %int %int_0 %start %next %step
        %sum = OpPhi %int %int_0 %start %after %step
               OpLoopMerge %done %step None
               OpBranch %test
       %test = OpLabel
      %inside = OpSLessThan %bool %i %int_7
               OpBranchConditional %inside %body %done
       %body = OpLabel
      %place = OpAccessChain %element %data %int_0 %i
      %value = OpLoad %int %place
               OpSelectionMerge %joined None
               OpSwitch %value %joined 0 %zero 1 %one 2 %two
       %zero = OpLabel
       %more = OpIAdd %int %sum %int_1
               OpBranch %joined
        %one = OpLabel
       %tens = OpIAdd %int %sum %int_10
    %following = OpIAdd %int %i %int_1
     %place2 = OpAccessChain %element %data %int_0 %following
     %value2 = OpLoad %int %place2
               OpSelectionMerge %inner None
               OpSwitch %value2 %inner 5 %five
       %five = OpLabel
     %large1 = OpIAdd %int %tens %int_1000
               OpBranch %done
      %inner = OpLabel
               OpBranch %joined
        %two = OpLabel
     %large2 = OpIAdd %int %sum %int_1000
               OpBranch %done
     %joined = OpLabel
      %after = OpPhi %int %sum %body %more %zero %tens %inner
               OpBranch %step
       %step = OpLabel
       %next = OpIAdd %int %i %int_1
               OpBranch %head
       %done = OpLabel
     %result = OpPhi %int %sum %test %large1 %five %large2 %two
       %last = OpAccessChain %element %data %int_0 %int_7
               OpStore %last %result
               OpReturn
               OpFunctionEnd
"""


def test_a_flag_follows_every_switch(tmp_path):
    path = tmp_path / "loop.spvasm"
    path.write_text(MODULE, encoding="utf-8")
    code = translate(str(path), backend="cgl", format_output=False)
    flags = re.findall(r"bool (leave_\w+) = false;", code)
    assert len(flags) == 2
    for flag in flags:
        assert re.search(rf"if \({flag}\) {{\s*break;", code)


@pytest.mark.skipif(not shutil.which("spirv-as"), reason="needs spirv-as")
def test_the_module_is_valid(tmp_path):
    path = tmp_path / "loop.spvasm"
    path.write_text(MODULE, encoding="utf-8")
    module = tmp_path / "loop.spv"
    command = ["spirv-as", "--target-env", "vulkan1.1", str(path), "-o", str(module)]
    subprocess.run(command, check=True)
    if shutil.which("spirv-val"):
        subprocess.run(
            ["spirv-val", "--target-env", "vulkan1.1", str(module)], check=True
        )


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize(
    "data, total",
    [
        ([0, 1, 0, 3, 0, 0, 0], 15),
        ([0, 1, 1, 5, 0, 0, 0], 1021),
        ([0, 0, 2, 0, 0, 0, 0], 1002),
    ],
)
def test_the_loop_ends_where_the_module_ends_it(tmp_path, target, data, total):
    (words,) = _results(tmp_path, target, MODULE, ".spvasm", [[*data, 0]])
    assert words == [*data, total]
