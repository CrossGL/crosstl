"""SPV_EXT_replicated_composites: composites made of one value."""

import re

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

SOURCE = """; SPIR-V
; Version: 1.3
               OpCapability Shader
               OpCapability ReplicatedCompositesEXT
               OpExtension "SPV_EXT_replicated_composites"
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
       %vec3 = OpTypeVector %int 3
      %int_0 = OpConstant %int 0
      %int_1 = OpConstant %int 1
      %int_2 = OpConstant %int 2
      %int_7 = OpConstant %int 7
      %array = OpTypeArray %vec3 %int_2
       %pair = OpTypeStruct %int %int
      %words = OpTypeRuntimeArray %int
          %B = OpTypeStruct %words
      %ptr_B = OpTypePointer StorageBuffer %B
    %ptr_int = OpTypePointer StorageBuffer %int
          %b = OpVariable %ptr_B StorageBuffer
     %sevens = OpConstantCompositeReplicateEXT %vec3 %int_7
       %rows = OpConstantCompositeReplicateEXT %array %sevens
       %main = OpFunction %void None %fn
      %label = OpLabel
         %p0 = OpAccessChain %ptr_int %b %int_0 %int_0
         %p1 = OpAccessChain %ptr_int %b %int_0 %int_1
          %x = OpLoad %int %p0
          %v = OpCompositeConstructReplicateEXT %vec3 %x
          %s = OpCompositeConstructReplicateEXT %pair %x
        %row = OpCompositeExtract %vec3 %rows 1
        %sum = OpIAdd %vec3 %v %row
          %y = OpCompositeExtract %int %sum 2
          %z = OpCompositeExtract %int %s 1
          %w = OpIMul %int %y %z
               OpStore %p1 %w
               OpReturn
               OpFunctionEnd
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "slang", "wgsl"])
def test_every_constituent_has_the_value(tmp_path, target):
    [words] = _results(tmp_path, target, SOURCE, ".spvasm", [[5, 0]])
    assert words == [5, (5 + 7) * 5]


def test_an_array_sized_by_a_specialization_constant_is_refused(tmp_path):
    path = tmp_path / "shader.spvasm"
    path.write_text(re.sub(r"(%int_2 = Op)", r"\1Spec", SOURCE))
    with pytest.raises(Exception, match="number of parts is not known"):
        crosstl.translate(str(path), "metal")
