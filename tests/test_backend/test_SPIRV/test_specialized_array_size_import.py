"""Array extents in SPIR-V may depend on pipeline constants."""

import re
import shutil
import subprocess

import pytest

import crosstl

MODULE = """
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpName %tile "tile"
NAME
OpDecorate %width SpecId 7
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%width = OpSpecConstant %uint 4
%more = OpSpecConstantOp %uint IAdd %width %one
%array = OpTypeArray %uint EXTENT
%ptr = OpTypePointer Workgroup %array
%element = OpTypePointer Workgroup %uint
%tile = OpVariable %ptr Workgroup
%main = OpFunction %void None %fn
%entry = OpLabel
%slot = OpAccessChain %element %tile %one
OpStore %slot %width
OpReturn
OpFunctionEnd
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "array.spvasm"
    path.write_text(source)
    return crosstl.translate(path, backend=target, format_output=False)


def _validate(tmp_path, code):
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        asm = tmp_path / "array-out.spvasm"
        binary = asm.with_suffix(".spv")
        asm.write_text(code)
        subprocess.run(
            ["spirv-as", "--target-env", "vulkan1.1", asm, "-o", binary], check=True
        )
        subprocess.run(["spirv-val", "--target-env", "vulkan1.1", binary], check=True)


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("derived", [False, True])
def test_array_tracks_the_specialized_value_in_every_form(tmp_path, named, derived):
    source = MODULE.replace("NAME", 'OpName %width "width"' if named else "")
    source = source.replace("EXTENT", "%more" if derived else "%width")
    _validate(tmp_path, source)

    name = "width" if named else "spec_constant_7"
    size = f"({name} + 1)" if derived else name
    cgl = _translate(tmp_path, source, "cgl")
    assert f"groupshared uint tile[{size}];" in cgl
    assert f"shared uint tile[{size}];" in _translate(tmp_path, source, "glsl")
    assert f"var<workgroup> tile: array<u32, {size}>;" in _translate(
        tmp_path, source, "wgsl"
    )

    assembly = _translate(tmp_path, source, "spirv")
    width = re.search(r"OpDecorate (%\w+) SpecId 7\b", assembly).group(1)
    if derived:
        width = re.search(
            rf"(%\w+) = OpSpecConstantOp %\w+ IAdd {width} %\w+", assembly
        ).group(1)
    assert re.search(rf"OpTypeArray %\w+ {width}\b", assembly)
    _validate(tmp_path, assembly)


def test_named_ordinary_array_extent_is_still_a_literal(tmp_path):
    source = MODULE.replace("NAME", 'OpName %width "width"')
    source = (
        source.replace("OpDecorate %width SpecId 7", "")
        .replace("OpSpecConstant %uint 4", "OpConstant %uint 4")
        .replace("EXTENT", "%width")
    )
    assert "groupshared uint tile[4];" in _translate(tmp_path, source, "cgl")


VERTEX = """
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %left %right %copied
OpName %width "width"
OpName %left "left"
OpName %right "right"
OpName %copied "copied"
OpName %pair "Pair"
OpMemberName %pair 0 "first"
OpMemberName %pair 1 "second"
OpDecorate %width SpecId 7
OpDecorate %height SpecId 8
OpDecorate %left Location 0
OpDecorate %right Location 8
OpDecorate %copied Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%vec = OpTypeVector %float 4
%width = OpSpecConstant %uint 2
%height = OpSpecConstant %uint 2
%row = OpTypeArray %vec %width
%column = OpTypeArray %vec %height
%pair = OpTypeStruct %row %column
%inrow = OpTypePointer Input %row
%incolumn = OpTypePointer Input %column
%outrow = OpTypePointer Output %row
%left = OpVariable %inrow Input
%right = OpVariable %incolumn Input
%copied = OpVariable %outrow Output
%main = OpFunction %void None %fn
%entry = OpLabel
%a = OpLoad %row %left
%b = OpLoad %column %right
%values = OpCompositeConstruct %pair %a %b
%copy = OpCompositeExtract %row %values 0
OpStore %copied %copy
OpReturn
OpFunctionEnd
"""


def test_stage_arrays_keep_the_same_specialization_as_structure_members(tmp_path):
    # The two lengths have the same default but can vary independently at
    # pipeline creation. Only one has an OpName.
    _validate(tmp_path, VERTEX)
    cgl = _translate(tmp_path, VERTEX, "cgl")
    assert "float4 left[width] @input @location(0);" in cgl
    assert "float4 right[spec_constant_8] @input @location(8);" in cgl
    assert "float4 copied[width] @output @location(0);" in cgl
    assembly = _translate(tmp_path, VERTEX, "spirv")
    _validate(tmp_path, assembly)
    for spec_id in (7, 8):
        size = re.search(rf"OpDecorate (%\w+) SpecId {spec_id}\b", assembly).group(1)
        array = re.search(rf"(%\w+) = OpTypeArray %\w+ {size}\b", assembly).group(1)
        assert f"OpTypePointer Input {array}\n" in assembly
        if spec_id == 7:
            assert f"OpTypePointer Output {array}\n" in assembly


def test_named_ordinary_stage_array_lengths_remain_literals(tmp_path):
    source = VERTEX.replace("OpDecorate %width SpecId 7", "").replace(
        "%width = OpSpecConstant", "%width = OpConstant"
    )
    _validate(tmp_path, source)
    cgl = _translate(tmp_path, source, "cgl")
    assert "float4 left[2] @input @location(0);" in cgl
    assert "float4 copied[2] @output @location(0);" in cgl
    assert "float4 right[spec_constant_8] @input @location(8);" in cgl
    _validate(tmp_path, _translate(tmp_path, source, "spirv"))
