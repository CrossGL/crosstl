"""SPIR-V locals and parameters that share a name with a block member or a module variable."""

import re

import crosstl

SOURCE = """
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %color
               OpExecutionMode %main OriginUpperLeft
               OpName %main "main"
               OpName %Material "Material"
               OpMemberName %Material 0 "metallic"
               OpMemberName %Material 1 "gain"
               OpName %material "material"
               OpName %color "color"
               OpName %scale "scale"
               OpName %gain "gain"
               OpName %metallic "metallic"
               OpName %other "other"
               OpDecorate %Material Block
               OpMemberDecorate %Material 0 Offset 0
               OpMemberDecorate %Material 1 Offset 4
               OpDecorate %material DescriptorSet 0
               OpDecorate %material Binding 0
               OpDecorate %color Location 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
        %int = OpTypeInt 32 1
         %i0 = OpConstant %int 0
         %i1 = OpConstant %int 1
    %v4float = OpTypeVector %float 4
   %Material = OpTypeStruct %float %float
   %ptr_block = OpTypePointer Uniform %Material
   %ptr_member = OpTypePointer Uniform %float
   %ptr_local = OpTypePointer Function %float
   %ptr_color = OpTypePointer Output %v4float
   %scale_type = OpTypeFunction %float %float
   %material = OpVariable %ptr_block Uniform
      %color = OpVariable %ptr_color Output
       %main = OpFunction %void None %fn
      %entry = OpLabel
   %metallic = OpVariable %ptr_local Function
      %other = OpVariable %ptr_local Function
         %p0 = OpAccessChain %ptr_member %material %i0
         %v0 = OpLoad %float %p0
               OpStore %metallic %v0
         %v1 = OpLoad %float %metallic
         %v2 = OpFunctionCall %float %scale %v1
               OpStore %other %v2
         %v3 = OpLoad %float %other
         %v4 = OpCompositeConstruct %v4float %v3 %v3 %v3 %v3
               OpStore %color %v4
               OpReturn
               OpFunctionEnd
      %scale = OpFunction %float None %scale_type
       %gain = OpFunctionParameter %float
     %entry2 = OpLabel
         %p1 = OpAccessChain %ptr_member %material %i1
         %g1 = OpLoad %float %p1
         %r1 = OpFMul %float %gain %g1
               OpReturnValue %r1
               OpFunctionEnd
"""


def test_local_and_parameter_do_not_hide_a_block_member(tmp_path):
    path = tmp_path / "shader.frag.spvasm"
    path.write_text(SOURCE)
    for backend in ("crossgl", "directx", "metal", "opengl"):
        code = crosstl.translate(str(path), backend=backend)
        # The local reads the member, and the parameter multiplies it.
        assert re.search(r"\bmetallic_1 = (?:\w+\.)?metallic;", code), code
        assert re.search(r"\bgain_1 \* (?:\w+\.)?gain\b", code), code
        # A name of its own stays.
        assert re.search(r"\bother = scale\(metallic_1", code), code
