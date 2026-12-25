"""Built-ins of the input vertices that a SPIR-V module declares as one array each, as DXC and slangc write them."""

import shutil
import subprocess

import pytest

from crosstl import translate

GEOMETRY = """
OpCapability Geometry
OpCapability ClipDistance
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %main "main" %inClip %inPosition %outPosition %outClip
OpExecutionMode %main OutputVertices 3
OpExecutionMode %main Invocations 1
OpExecutionMode %main Triangles
OpExecutionMode %main OutputTriangleStrip
OpDecorate %inClip BuiltIn ClipDistance
OpDecorate %inPosition BuiltIn Position
OpDecorate %outPosition BuiltIn Position
OpDecorate %outClip BuiltIn ClipDistance
%uint = OpTypeInt 32 0
%u0 = OpConstant %uint 0
%u1 = OpConstant %uint 1
%u2 = OpConstant %uint 2
%u3 = OpConstant %uint 3
%float = OpTypeFloat 32
%float4 = OpTypeVector %float 4
%clip = OpTypeArray %float %u2
%clips = OpTypeArray %clip %u3
%positions = OpTypeArray %float4 %u3
%pClips = OpTypePointer Input %clips
%pPositions = OpTypePointer Input %positions
%pFloat = OpTypePointer Input %float
%oFloat4 = OpTypePointer Output %float4
%oFloat = OpTypePointer Output %float
%oClip = OpTypePointer Output %clip
%void = OpTypeVoid
%fn = OpTypeFunction %void
%inClip = OpVariable %pClips Input
%inPosition = OpVariable %pPositions Input
%outPosition = OpVariable %oFloat4 Output
%outClip = OpVariable %oClip Output
%main = OpFunction %void None %fn
%entry = OpLabel
%all = OpLoad %positions %inPosition
%first = OpCompositeExtract %float4 %all 0
%second = OpCompositeExtract %float %all 1 2
%place = OpAccessChain %pFloat %inClip %u2 %u1
%distance = OpLoad %float %place
%sum = OpFAdd %float %distance %second
%o0 = OpAccessChain %oFloat %outClip %u0
%o1 = OpAccessChain %oFloat %outClip %u1
OpStore %outPosition %first
OpStore %o0 %sum
OpStore %o1 %distance
OpEmitVertex
OpEndPrimitive
OpReturn
OpFunctionEnd
"""

HULL = """
OpCapability Tessellation
OpMemoryModel Logical GLSL450
OpEntryPoint TessellationControl %main "main" %outer %inner %outPosition %inPosition %id
OpExecutionMode %main SpacingEqual
OpExecutionMode %main VertexOrderCw
OpExecutionMode %main Triangles
OpExecutionMode %main OutputVertices 3
OpDecorate %outer BuiltIn TessLevelOuter
OpDecorate %outer Patch
OpDecorate %inner BuiltIn TessLevelInner
OpDecorate %inner Patch
OpDecorate %outPosition BuiltIn Position
OpDecorate %inPosition BuiltIn Position
OpDecorate %id BuiltIn InvocationId
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%bool = OpTypeBool
%u0 = OpConstant %uint 0
%u2 = OpConstant %uint 2
%i2 = OpConstant %int 2
%i3 = OpConstant %int 3
%i4 = OpConstant %int 4
%u264 = OpConstant %uint 264
%u4 = OpConstant %uint 4
%float = OpTypeFloat 32
%f1 = OpConstant %float 1
%f2 = OpConstant %float 2
%float4 = OpTypeVector %float 4
%four = OpTypeArray %float %i4
%two = OpTypeArray %float %i2
%positions = OpTypeArray %float4 %i3
%oFour = OpTypePointer Output %four
%oTwo = OpTypePointer Output %two
%oPositions = OpTypePointer Output %positions
%oFloat4 = OpTypePointer Output %float4
%iPositions = OpTypePointer Input %positions
%iFloat4 = OpTypePointer Input %float4
%iInt = OpTypePointer Input %int
%outer = OpVariable %oFour Output
%inner = OpVariable %oTwo Output
%outPosition = OpVariable %oPositions Output
%inPosition = OpVariable %iPositions Input
%id = OpVariable %iInt Input
%main = OpFunction %void None %fn
%entry = OpLabel
%signed = OpLoad %int %id
%index = OpBitcast %uint %signed
%from = OpAccessChain %iFloat4 %inPosition %index
%value = OpLoad %float4 %from
%to = OpAccessChain %oFloat4 %outPosition %index
OpStore %to %value
OpControlBarrier %u2 %u4 %u0
%isFirst = OpIEqual %bool %index %u0
OpSelectionMerge %done None
OpBranchConditional %isFirst %patch %done
%patch = OpLabel
%outers = OpCompositeConstruct %four %f1 %f2 %f1 %f2
OpStore %outer %outers
%inners = OpCompositeConstruct %two %f2 %f2
OpStore %inner %inners
OpBranch %done
%done = OpLabel
OpReturn
OpFunctionEnd
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.spvasm"
    path.write_text(source, encoding="utf-8")
    return translate(str(path), backend=target, format_output=False)


def _check(tmp_path, tool, arguments, name, code):
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    command = [tool, *(str(path) if part is None else part for part in arguments)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_input_vertices_are_read_through_gl_in(tmp_path):
    code = _translate(tmp_path, GEOMETRY, "cgl")

    assert "gl_in[2].gl_ClipDistance[1]" in code
    assert "gl_Position = gl_in[0].gl_Position;" in code
    assert "gl_in[1].gl_Position[2]" in code
    assert "@input @gl_Position" not in code


def test_input_vertices_compile_as_glsl(tmp_path):
    code = _translate(tmp_path, GEOMETRY, "opengl")
    _check(tmp_path, "glslangValidator", ["-S", "geom", None], "shader.geom", code)


def test_input_vertices_compile_as_hlsl(tmp_path):
    code = _translate(tmp_path, GEOMETRY, "directx")

    assert "SV_ClipDistance" in code
    _check(tmp_path, "dxc", ["-T", "gs_6_0", "-E", "GSMain", None], "shader.hlsl", code)


def test_a_module_without_a_vertex_array_is_left_alone(tmp_path):
    source = GEOMETRY.replace("OpDecorate %inClip BuiltIn ClipDistance\n", "").replace(
        "OpDecorate %inPosition BuiltIn Position\n",
        "OpDecorate %inPosition Location 0\nOpDecorate %inClip Location 1\n",
    )
    code = _translate(tmp_path, source, "cgl")

    assert "gl_in" not in code
    assert "inPosition[3] @input @location(0)" in code


def test_the_levels_of_a_patch_are_written_one_by_one(tmp_path):
    code = _translate(tmp_path, HULL, "cgl")

    assert "gl_TessLevelOuter[1] = 2.0;" in code
    assert "gl_TessLevelInner[1] = 2.0;" in code
    assert (
        "gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;"
        in code
    )
    assert "barrier();" in code


def test_a_hull_shader_compiles_as_glsl(tmp_path):
    code = _translate(tmp_path, HULL, "opengl")
    _check(tmp_path, "glslangValidator", ["-S", "tesc", None], "shader.tesc", code)


def test_a_hull_shader_compiles_as_hlsl(tmp_path):
    code = _translate(tmp_path, HULL, "directx")
    _check(tmp_path, "dxc", ["-T", "hs_6_0", "-E", "HSMain", None], "shader.hlsl", code)


def test_a_barrier_takes_the_stage_that_reaches_it(tmp_path):
    vertex = """OpEntryPoint Vertex %vmain "vmain"
"""
    function = """%vmain = OpFunction %void None %fn
%ventry = OpLabel
OpReturn
OpFunctionEnd
"""
    source = HULL.replace("OpExecutionMode", vertex + "OpExecutionMode", 1) + function
    code = _translate(tmp_path, source, "cgl")

    assert "workgroupExecutionBarrier" not in code
    assert "barrier();" in code


DISTANCES = """
shader main {
    struct gl_PerVertex { float4 gl_Position; float gl_ClipDistance[2]; }
    tessellation_evaluation {
        layout(triangles, equal_spacing, ccw) in;
        float gl_ClipDistance[2] @output @gl_ClipDistance;
        float4 gl_Position @output @gl_Position;
        void main() {
            gl_Position = gl_in[0].gl_Position;
            float both[2] = gl_in[1].gl_ClipDistance;
            for (int i = 0; i < 2; i++) { gl_ClipDistance[i] = both[i]; }
        }
    }
}
"""


def test_whole_distance_arrays_get_their_size_in_glsl(tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text(DISTANCES, encoding="utf-8")
    code = translate(str(path), backend="opengl", format_output=False)

    assert "out float gl_ClipDistance[2];" in code
    assert "} gl_in[];" in code
    _check(tmp_path, "glslangValidator", ["-S", "tese", None], "shader.tese", code)


COMPARE = """
OpCapability Shader
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %place %color
OpExecutionMode %main OriginUpperLeft
OpDecorate %place Location 0
OpDecorate %color Location 0
OpDecorate %shadow DescriptorSet 0
OpDecorate %shadow Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%float4 = OpTypeVector %float 4
%image = OpTypeImage %float 2D 1 1 0 1 Unknown
%sampled = OpTypeSampledImage %image
%pSampled = OpTypePointer UniformConstant %sampled
%iFloat4 = OpTypePointer Input %float4
%oFloat = OpTypePointer Output %float
%f1 = OpConstant %float 1
%shadow = OpVariable %pSampled UniformConstant
%place = OpVariable %iFloat4 Input
%color = OpVariable %oFloat Output
%main = OpFunction %void None %fn
%entry = OpLabel
%p = OpLoad %float4 %place
%x = OpCompositeExtract %float %p 0
%y = OpCompositeExtract %float %p 1
%z = OpCompositeExtract %float %p 2
%all = OpCompositeConstruct %float4 %x %y %f1 %z
%depth = OpCompositeExtract %float %all 3
%map = OpLoad %sampled %shadow
%lit = OpImageSampleDrefImplicitLod %float %map %all %depth
OpStore %color %lit
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize("target", ["slang", "directx", "opengl", "metal", "wgsl"])
def test_a_depth_that_glslang_packs_into_the_coordinate(tmp_path, target):
    code = _translate(tmp_path, COMPARE, target)

    assert "place" in code


def test_an_element_of_a_vector_put_together_is_that_element(tmp_path):
    code = _translate(tmp_path, COMPARE, "cgl")

    assert "1.0, place.z).xyz, place.z)" in code.replace("place[2]", "place.z")


def test_an_element_of_a_vector_is_a_depth_in_slang(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        """
        Texture2DArray<float> shadow; SamplerComparisonState compare; RWStructuredBuffer<float> lit;
        [numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
            float2 p = id.xy;
            lit[0] = shadow.SampleCmpLevelZero(compare, float3(p, 1), float4(p.x, p.y, 1, 0.5)[3]);
        }
        """,
        encoding="utf-8",
    )
    code = translate(str(path), backend="slang", format_output=False)

    assert "SampleCmpLevel(compare" in code
