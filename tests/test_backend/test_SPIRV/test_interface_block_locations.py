"""The members of a SPIR-V interface block take the locations that follow the block's own, decorated or not."""

import re

import pytest

from crosstl import translate

VERTEX = """
OpCapability Shader
OpCapability Float64
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %data %position
OpName %Data "Data"
OpMemberName %Data 0 "wide"
OpMemberName %Data 1 "turn"
OpMemberName %Data 2 "index"
OpMemberName %Data 3 "uv"
OpMemberName %Data 4 "shade"
OpMemberName %Data 5 "list"
OpMemberName %Data 6 "last"
OpDecorate %Data Block
OpDecorate %data Location 2
OpMemberDecorate %Data 0 Flat
OpMemberDecorate %Data 2 Flat
OpMemberDecorate %Data 4 NoPerspective
OpMemberDecorate %Data 5 Centroid
MEMBERS
OpDecorate %position BuiltIn Position
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%double = OpTypeFloat 64
%int = OpTypeInt 32 1
%uint = OpTypeInt 32 0
%u2 = OpConstant %uint 2
%i3 = OpConstant %int 3
%i6 = OpConstant %int 6
%one = OpConstant %float 1
%float2 = OpTypeVector %float 2
%float3 = OpTypeVector %float 3
%float4 = OpTypeVector %float 4
%double3 = OpTypeVector %double 3
%turn = OpTypeMatrix %float3 3
%list = OpTypeArray %float2 %u2
%Data = OpTypeStruct %double3 %turn %int %float2 %float %list %float
%pData = OpTypePointer Output %Data
%pFloat = OpTypePointer Output %float
%pFloat4 = OpTypePointer Output %float4
%data = OpVariable %pData Output
%position = OpVariable %pFloat4 Output
%corner = OpConstantComposite %float4 %one %one %one %one
%main = OpFunction %void None %fn
%entry = OpLabel
%last = OpAccessChain %pFloat %data %i6
OpStore %last %one
OpStore %position %corner
OpReturn
OpFunctionEnd
"""


def locations(tmp_path, members=""):
    path = tmp_path / "vertex.spvasm"
    path.write_text(VERTEX.replace("MEMBERS", members), encoding="utf-8")
    code = translate(str(path), backend="cgl", format_output=False)
    return {
        name: int(place)
        for name, place in re.findall(
            r"(\w+)(?:\[\d+\])? @output @location\((\d+)\)", code
        )
    }, code


def test_a_decorated_member_keeps_its_place_in_the_block(tmp_path):
    places, code = locations(tmp_path)
    assert places == {
        # A double3 takes two locations, a matrix one for each column, an array those of its elements.
        "wide": 2,
        "turn": 4,
        "index": 7,
        "uv": 8,
        "shade": 9,
        "list": 10,
        "last": 12,
    }
    for name, qualifier in {
        "wide": "flat",
        "index": "flat",
        "shade": "noperspective",
        "list": "centroid",
    }.items():
        assert re.search(rf"\b{name}\b[^;\n]*@{qualifier}\b", code)


def test_members_follow_one_that_states_its_own_location(tmp_path):
    places, _ = locations(tmp_path, "OpMemberDecorate %Data 3 Location 20")
    assert places == {
        "wide": 2,
        "turn": 4,
        "index": 7,
        "uv": 20,
        "shade": 21,
        "list": 22,
        "last": 24,
    }


@pytest.mark.parametrize("qualifier", ["Flat", "Patch"])
def test_opengl_output_states_the_location_of_every_member(tmp_path, qualifier):
    stage = "Vertex" if qualifier == "Flat" else "TessellationEvaluation"
    storage = "Output" if qualifier == "Flat" else "Input"
    modes = "".join(
        f"OpExecutionMode %main {mode}\n"
        for mode in ("Triangles", "SpacingEqual", "VertexOrderCcw")
        if qualifier == "Patch"
    )
    path = tmp_path / "block.spvasm"
    path.write_text(
        f"""
OpCapability Shader
OpCapability Tessellation
OpMemoryModel Logical GLSL450
OpEntryPoint {stage} %main "main" %block %position
{modes}OpName %Block "Block"
OpMemberName %Block 0 "level"
OpMemberName %Block 1 "tint"
OpDecorate %Block Block
OpDecorate %block Location 6
OpMemberDecorate %Block 0 {qualifier}
OpMemberDecorate %Block 1 {qualifier}
OpDecorate %position BuiltIn Position
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%float4 = OpTypeVector %float 4
%Block = OpTypeStruct %float %float4
%pBlock = OpTypePointer {storage} %Block
%pFloat4 = OpTypePointer Output %float4
%block = OpVariable %pBlock {storage}
%position = OpVariable %pFloat4 Output
%one = OpConstant %float 1
%corner = OpConstantComposite %float4 %one %one %one %one
%main = OpFunction %void None %fn
%entry = OpLabel
OpStore %position %corner
OpReturn
OpFunctionEnd
""",
        encoding="utf-8",
    )
    code = translate(str(path), backend="opengl", format_output=False)
    word = f"{qualifier.lower()} {'out' if storage == 'Output' else 'in'}"
    assert re.search(rf"layout\(location = 6\) {word} float level;", code)
    assert re.search(rf"layout\(location = 7\) {word} vec4 tint;", code)
