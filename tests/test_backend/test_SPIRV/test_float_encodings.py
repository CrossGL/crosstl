"""The SPIR-V importer refuses an ``OpTypeFloat`` with a floating-point encoding operand.

``OpTypeFloat 16 BFloat16KHR`` (SPV_KHR_bfloat16) imported as ``half``, so the bfloat16 conversions below became
binary16 conversions without a diagnostic. The FP8 encodings of SPV_EXT_float8 have no CrossGL type either.
"""

import pytest

from crosstl.backend.SPIRV import VulkanCrossGLCodeGen
from crosstl.backend.SPIRV.float_encodings import SpirvFloatEncodingUnsupportedError
from crosstl.backend.SPIRV.VulkanLexer import VulkanLexer
from crosstl.backend.SPIRV.VulkanParser import VulkanParser

MODULE = """
               OpCapability Shader
               OpCapability {capability}
               OpExtension "{extension}"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %buf
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %arr ArrayStride 4
               OpMemberDecorate %B 0 Offset 0
               OpDecorate %B Block
               OpDecorate %buf DescriptorSet 0
               OpDecorate %buf Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
      %float = OpTypeFloat 32
     %narrow = OpTypeFloat {width} {encoding}
        %int = OpTypeInt 32 1
      %int_0 = OpConstant %int 0
        %arr = OpTypeRuntimeArray %float
          %B = OpTypeStruct %arr
       %ptrB = OpTypePointer StorageBuffer %B
       %ptrF = OpTypePointer StorageBuffer %float
        %buf = OpVariable %ptrB StorageBuffer
       %main = OpFunction %void None %fn
      %entry = OpLabel
          %p = OpAccessChain %ptrF %buf %int_0 %int_0
          %x = OpLoad %float %p
          %n = OpFConvert %narrow %x
          %w = OpFConvert %float %n
               OpStore %p %w
               OpReturn
               OpFunctionEnd
"""


def _crossgl(assembly):
    ast = VulkanParser(VulkanLexer(assembly).tokenize()).parse()
    return VulkanCrossGLCodeGen.VulkanToCrossGLConverter().generate(ast)


@pytest.mark.parametrize(
    ("width", "encoding", "capability", "extension"),
    [
        ("16", "BFloat16KHR", "BFloat16TypeKHR", "SPV_KHR_bfloat16"),
        ("8", "Float8E4M3EXT", "Float8EXT", "SPV_EXT_float8"),
        ("8", "Float8E5M2EXT", "Float8EXT", "SPV_EXT_float8"),
    ],
)
def test_a_float_type_with_an_encoding_is_refused(
    width, encoding, capability, extension
):
    assembly = MODULE.format(
        width=width, encoding=encoding, capability=capability, extension=extension
    )

    with pytest.raises(SpirvFloatEncodingUnsupportedError, match=encoding) as refused:
        _crossgl(assembly)
    assert refused.value.code.endswith("spirv-float-encoding-unsupported")


def test_an_ieee_half_still_imports_as_half():
    assembly = MODULE.format(
        width="16", encoding="", capability="Float16", extension="SPV_KHR_16bit_storage"
    )

    assert "half(" in _crossgl(assembly)
