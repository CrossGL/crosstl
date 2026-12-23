"""A CrossGL name spelled ``_`` in the rust-gpu output.

``_`` is Rust's wildcard pattern, not an identifier: a binding may be named ``_``, but an expression cannot read it
(``error: in expressions, `_` can only be used on the left-hand side of an assignment``). glslang gives an anonymous
block instance the empty ``OpName``, so the SPIR-V importer names it ``_``. The Rust output renames it ``__``, as it
appends ``_`` to the other names Rust reserves, at every declaration and use. Each crate compiles with rust-gpu for
Vulkan 1.1 when rust-gpu is available.
"""

from __future__ import annotations

import re

import crosstl

from .test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
    generate_code,
    parse_code,
    tokenize_code,
)

# glslang 11 for: buffer B1 { float outp[]; }; buffer B0 { float fin[]; }; outp[i] = float(gl_LocalInvocationIndex);
_ANONYMOUS_BLOCKS_SPVASM = """\
               OpCapability Shader
          %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %gl_GlobalInvocationID %gl_LocalInvocationIndex
               OpExecutionMode %main LocalSize 1 1 1
               OpSource GLSL 460
               OpName %main "main"
               OpName %i "i"
               OpName %gl_GlobalInvocationID "gl_GlobalInvocationID"
               OpName %B1 "B1"
               OpMemberName %B1 0 "outp"
               OpName %_ ""
               OpName %gl_LocalInvocationIndex "gl_LocalInvocationIndex"
               OpName %B0 "B0"
               OpMemberName %B0 0 "fin"
               OpName %__0 ""
               OpDecorate %gl_GlobalInvocationID BuiltIn GlobalInvocationId
               OpDecorate %_runtimearr_float ArrayStride 4
               OpDecorate %B1 Block
               OpMemberDecorate %B1 0 Offset 0
               OpDecorate %_ Binding 1
               OpDecorate %_ DescriptorSet 0
               OpDecorate %gl_LocalInvocationIndex BuiltIn LocalInvocationIndex
               OpDecorate %_runtimearr_float_0 ArrayStride 4
               OpDecorate %B0 Block
               OpMemberDecorate %B0 0 Offset 0
               OpDecorate %__0 Binding 0
               OpDecorate %__0 DescriptorSet 0
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
       %uint = OpTypeInt 32 0
%_ptr_Function_uint = OpTypePointer Function %uint
     %v3uint = OpTypeVector %uint 3
%_ptr_Input_v3uint = OpTypePointer Input %v3uint
%gl_GlobalInvocationID = OpVariable %_ptr_Input_v3uint Input
     %uint_0 = OpConstant %uint 0
%_ptr_Input_uint = OpTypePointer Input %uint
      %float = OpTypeFloat 32
%_runtimearr_float = OpTypeRuntimeArray %float
         %B1 = OpTypeStruct %_runtimearr_float
%_ptr_StorageBuffer_B1 = OpTypePointer StorageBuffer %B1
          %_ = OpVariable %_ptr_StorageBuffer_B1 StorageBuffer
        %int = OpTypeInt 32 1
      %int_0 = OpConstant %int 0
%gl_LocalInvocationIndex = OpVariable %_ptr_Input_uint Input
%_ptr_StorageBuffer_float = OpTypePointer StorageBuffer %float
%_runtimearr_float_0 = OpTypeRuntimeArray %float
         %B0 = OpTypeStruct %_runtimearr_float_0
%_ptr_StorageBuffer_B0 = OpTypePointer StorageBuffer %B0
        %__0 = OpVariable %_ptr_StorageBuffer_B0 StorageBuffer
       %main = OpFunction %void None %3
          %5 = OpLabel
          %i = OpVariable %_ptr_Function_uint Function
         %14 = OpAccessChain %_ptr_Input_uint %gl_GlobalInvocationID %uint_0
         %15 = OpLoad %uint %14
               OpStore %i %15
         %23 = OpLoad %uint %i
         %25 = OpLoad %uint %gl_LocalInvocationIndex
         %26 = OpConvertUToF %float %25
         %28 = OpAccessChain %_ptr_StorageBuffer_float %_ %int_0 %23
               OpStore %28 %26
               OpReturn
               OpFunctionEnd
"""


def _squashed(code):
    return re.sub(r"\s+", "", code)


def _reads_wildcard(code):
    """Whether ``code`` uses ``_`` anywhere other than as a whole binding."""
    return re.search(r"(?<![\w.])_(?![\w])", code) is not None


def test_anonymous_spirv_block_is_renamed_at_declaration_and_use(tmp_path):
    source = tmp_path / "anonymous_blocks.spvasm"
    source.write_text(_ANONYMOUS_BLOCKS_SPVASM, encoding="utf-8")
    code = crosstl.translate(str(source), backend="rust")
    assert "binding=1)]__:&mut[f32]" in _squashed(code), code
    assert "__[iasusize]=(gl_LocalInvocationIndexasf32);" in _squashed(code), code
    assert not _reads_wildcard(code), code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_buffer_parameter_and_field_named_underscore(tmp_path):
    code = generate_code(parse_code(tokenize_code("""
shader Probe {
    struct S { float _; };
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* _;
        float twice(float _) { return _ * 2.0; }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            S s;
            s._ = _[i];
            _[i] = twice(s._);
        }
    }
}
""")))
    squashed = _squashed(code)
    assert "pub__:f32," in squashed, code
    assert "binding=0)]__:&mut[f32]" in squashed, code
    assert "s.__=__[iasusize];" in squashed, code
    assert "pubfntwice(__:f32)->f32{return(__*2.0);}" in squashed, code
    assert not _reads_wildcard(code), code
    assert_generated_rust_smoke_compiles(code, tmp_path)
