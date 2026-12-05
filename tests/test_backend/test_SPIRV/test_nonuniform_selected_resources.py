"""SPIR-V input: the resources a non-uniform index selects.

glslang (and DXC) decorate a non-uniform resource index ``NonUniform``, and with it the access chain into the
resource array, the image or sampled image loaded through it and, from DXC, the ``OpSampledImage`` combining it with
a sampler. CrossGL's qualifier marks the index alone (``crosstl/translator/semantics/non_uniform_indices.py``), so
the importer writes ``tex[nonuniformEXT(k)]`` and no second qualifier around the selected value, which no generator
reads as an index qualifier.
"""

import shutil
import subprocess

import pytest

import crosstl

# glslang 15 output of
#   float a = textureLod(tex[nonuniformEXT(k)], uv, 0.0)[0];
#   vec4 b = textureLod(sampler2D(imgs[nonuniformEXT(k)], smp), uv, 0.0);
#   color = vec4(a) + b;
# for sampler2D tex[2], texture2D imgs[2] and sampler smp at bindings 0, 2 and 4 of set 0.
SELECTED = """               OpCapability Shader
               OpCapability ShaderNonUniform
               OpCapability SampledImageArrayNonUniformIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %tex %k %uv %imgs %smp %color
               OpExecutionMode %main OriginUpperLeft
               OpName %main "main"
               OpName %a "a"
               OpName %tex "tex"
               OpName %k "k"
               OpName %uv "uv"
               OpName %b "b"
               OpName %imgs "imgs"
               OpName %smp "smp"
               OpName %color "color"
               OpDecorate %tex Binding 0
               OpDecorate %tex DescriptorSet 0
               OpDecorate %k Flat
               OpDecorate %k Location 0
               OpDecorate %20 NonUniform
               OpDecorate %22 NonUniform
               OpDecorate %23 NonUniform
               OpDecorate %uv Location 1
               OpDecorate %imgs Binding 2
               OpDecorate %imgs DescriptorSet 0
               OpDecorate %39 NonUniform
               OpDecorate %41 NonUniform
               OpDecorate %42 NonUniform
SAMPLED_IMAGE_DECORATION
               OpDecorate %smp Binding 4
               OpDecorate %smp DescriptorSet 0
               OpDecorate %color Location 0
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
      %float = OpTypeFloat 32
%_ptr_Function_float = OpTypePointer Function %float
          %9 = OpTypeImage %float 2D 0 0 0 1 Unknown
         %10 = OpTypeSampledImage %9
       %uint = OpTypeInt 32 0
     %uint_2 = OpConstant %uint 2
%_arr_10_uint_2 = OpTypeArray %10 %uint_2
%_ptr_UniformConstant__arr_10_uint_2 = OpTypePointer UniformConstant %_arr_10_uint_2
        %tex = OpVariable %_ptr_UniformConstant__arr_10_uint_2 UniformConstant
        %int = OpTypeInt 32 1
%_ptr_Input_int = OpTypePointer Input %int
          %k = OpVariable %_ptr_Input_int Input
%_ptr_UniformConstant_10 = OpTypePointer UniformConstant %10
    %v2float = OpTypeVector %float 2
%_ptr_Input_v2float = OpTypePointer Input %v2float
         %uv = OpVariable %_ptr_Input_v2float Input
    %float_0 = OpConstant %float 0
    %v4float = OpTypeVector %float 4
%_ptr_Function_v4float = OpTypePointer Function %v4float
%_arr_9_uint_2 = OpTypeArray %9 %uint_2
%_ptr_UniformConstant__arr_9_uint_2 = OpTypePointer UniformConstant %_arr_9_uint_2
       %imgs = OpVariable %_ptr_UniformConstant__arr_9_uint_2 UniformConstant
%_ptr_UniformConstant_9 = OpTypePointer UniformConstant %9
         %43 = OpTypeSampler
%_ptr_UniformConstant_43 = OpTypePointer UniformConstant %43
        %smp = OpVariable %_ptr_UniformConstant_43 UniformConstant
%_ptr_Output_v4float = OpTypePointer Output %v4float
      %color = OpVariable %_ptr_Output_v4float Output
       %main = OpFunction %void None %3
          %5 = OpLabel
          %a = OpVariable %_ptr_Function_float Function
          %b = OpVariable %_ptr_Function_v4float Function
         %19 = OpLoad %int %k
         %20 = OpCopyObject %int %19
         %22 = OpAccessChain %_ptr_UniformConstant_10 %tex %20
         %23 = OpLoad %10 %22
         %27 = OpLoad %v2float %uv
         %30 = OpImageSampleExplicitLod %v4float %23 %27 Lod %float_0
         %32 = OpCompositeExtract %float %30 0
               OpStore %a %32
         %38 = OpLoad %int %k
         %39 = OpCopyObject %int %38
         %41 = OpAccessChain %_ptr_UniformConstant_9 %imgs %39
         %42 = OpLoad %9 %41
         %46 = OpLoad %43 %smp
         %47 = OpSampledImage %10 %42 %46
         %48 = OpLoad %v2float %uv
         %49 = OpImageSampleExplicitLod %v4float %47 %48 Lod %float_0
               OpStore %b %49
         %52 = OpLoad %float %a
         %53 = OpCompositeConstruct %v4float %52 %52 %52 %52
         %54 = OpLoad %v4float %b
         %55 = OpFAdd %v4float %53 %54
               OpStore %color %55
               OpReturn
               OpFunctionEnd
"""

# glslang leaves the OpSampledImage undecorated; DXC decorates it too.
DECORATIONS = {
    "glslang": "",
    "sampled image decorated": "               OpDecorate %47 NonUniform",
}


def translate(tmp_path, decoration, backend):
    path = tmp_path / "selected.spvasm"
    path.write_text(
        SELECTED.replace("SAMPLED_IMAGE_DECORATION\n", decoration + "\n"),
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend=backend)


@pytest.mark.parametrize("decoration", DECORATIONS.values(), ids=DECORATIONS)
def test_only_the_index_carries_the_qualifier(tmp_path, decoration):
    crossgl = translate(tmp_path, decoration, "cgl")

    assert "textureLod(tex[nonuniformEXT(k)], uv, 0.0)[0]" in crossgl
    assert "textureLod(imgs[nonuniformEXT(k)], smp, uv, 0.0)" in crossgl
    assert "nonuniformEXT(tex[" not in crossgl
    assert "nonuniformEXT(imgs[" not in crossgl


@pytest.mark.parametrize("decoration", DECORATIONS.values(), ids=DECORATIONS)
def test_hlsl_indexes_the_selected_texture_non_uniformly(tmp_path, decoration):
    hlsl = translate(tmp_path, decoration, "directx")

    assert "tex[NonUniformResourceIndex(input.k)]" in hlsl
    assert "imgs[NonUniformResourceIndex(input.k)]" in hlsl
    assert "NonUniformResourceIndex(tex[" not in hlsl
    assert "NonUniformResourceIndex(imgs[" not in hlsl


def test_slang_compiles_the_selected_textures(tmp_path):
    slang = translate(tmp_path, DECORATIONS["sampled image decorated"], "slang")

    assert "tex[NonUniformResourceIndex(input.k)]" in slang
    assert "imgs[NonUniformResourceIndex(input.k)]" in slang
    slangc = shutil.which("slangc")
    if slangc is None:
        return
    source = tmp_path / "selected.slang"
    source.write_text(slang, encoding="utf-8")
    result = subprocess.run(
        [slangc, str(source), "-target", "spirv", "-o", str(tmp_path / "out.spv")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
