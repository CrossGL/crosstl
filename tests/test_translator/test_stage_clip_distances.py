"""Clip and cull distance values keep their place in the target's distance array.

HLSL declares each clip or cull distance as its own float or float vector, ``SV_ClipDistanceN``; DXC packs them
into the one SPIR-V ``ClipDistance`` array in ascending semantic index. CrossGL keeps the index
(``gl_ClipDistanceN``), and GLSL, SPIR-V and Metal write every value to the elements DXC gives it. A Metal fragment
function reads them as user varyings. Metal has no cull distances, so those are refused.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.metal_varyings import MetalVaryingLinkError
from crosstl.translator.codegen.stage_distance_layout import (
    distance_layout,
    distance_semantic,
)
from tests.metal_compiler import compile_where_available

VERTEX_HLSL = """
struct VSInput { float4 Pos : POSITION0; };
struct VSOutput
{
    float4 Pos : SV_POSITION;
    float Upper : SV_ClipDistance1;
    float2 Lower : SV_ClipDistance0;
    float Cull : SV_CullDistance0;
    float3 Normal : NORMAL0;
};
VSOutput main(VSInput input)
{
    VSOutput output = (VSOutput)0;
    output.Pos = input.Pos;
    output.Lower = float2(input.Pos.x, input.Pos.y);
    output.Upper = input.Pos.z;
    output.Cull = input.Pos.w;
    output.Normal = input.Pos.xyz;
    return output;
}
"""

FRAGMENT_HLSL = """
struct PSInput
{
    float4 Pos : SV_POSITION;
    float Upper : SV_ClipDistance1;
    float2 Lower : SV_ClipDistance0;
    float3 Normal : NORMAL0;
};
float4 main(PSInput input) : SV_TARGET
{
    return float4(input.Normal * input.Lower.y, input.Upper);
}
"""


def _translate(tmp_path, source, name, backend, source_backend="directx"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=backend, format_output=False, source_backend=source_backend
    )


def _glslang(tmp_path, code, stage):
    if shutil.which("glslangValidator") is None:
        return
    path = tmp_path / f"out.{stage}"
    path.write_text(code)
    result = subprocess.run(
        ["glslangValidator", str(path)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _spirv_val(tmp_path, code):
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        return
    asm = tmp_path / "out.spvasm"
    asm.write_text(code)
    binary = tmp_path / "out.spv"
    for command in (
        ["spirv-as", "--target-env", "vulkan1.1", str(asm), "-o", str(binary)],
        ["spirv-val", "--target-env", "vulkan1.1", str(binary)],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr


def _spirv_element_stores(code, builtin_name):
    """``{element: stored value id}`` for stores through access chains into a distance built-in."""
    variable = re.search(rf"OpDecorate %(\w+) BuiltIn {builtin_name}\b", code).group(1)
    constants = {
        name: int(value)
        for name, value in re.findall(r"%(\w+) = OpConstant %\w+ (\d+)\b", code)
    }
    chains = {
        result: constants[index]
        for result, index in re.findall(
            rf"%(\w+) = OpAccessChain %\w+ %{variable} %(\w+)", code
        )
    }
    return {
        chains[pointer]: value
        for pointer, value in re.findall(r"OpStore %(\w+) %(\w+)", code)
        if pointer in chains
    }


def test_layout_orders_values_by_semantic_index_not_declaration():
    layout = distance_layout(
        [
            ("upper", "gl_ClipDistance1", "float", None),
            ("lower", "gl_ClipDistance", "vec2", None),
            ("cull", "gl_CullDistance", "float", None),
            ("normal", "Normal", "vec3", None),
        ]
    )

    assert [(s.name, s.offset, s.count) for s in layout.slots] == [
        ("lower", 0, 2),
        ("upper", 2, 1),
        ("cull", 0, 1),
    ]
    assert layout.size("gl_ClipDistance") == 3
    assert layout.size("gl_CullDistance") == 1
    assert distance_semantic("gl_CullDistance3") == ("gl_CullDistance", 3)
    assert distance_semantic("gl_Position") is None


def test_layout_refuses_shared_index_and_non_float_values():
    with pytest.raises(ValueError, match="share semantic index 0"):
        distance_layout(
            [("a", "gl_ClipDistance", "float", None)]
            + [("b", "gl_ClipDistance0", "float", None)]
        )
    with pytest.raises(ValueError, match="float, a float vector or a float array"):
        distance_layout([("a", "gl_ClipDistance", "ivec2", None)])


def test_hlsl_import_keeps_the_semantic_index(tmp_path):
    crossgl = _translate(tmp_path, VERTEX_HLSL, "clip.vert", "cgl")

    assert "float Upper @ gl_ClipDistance1;" in crossgl
    assert "vec2 Lower @ gl_ClipDistance;" in crossgl
    assert "float Cull @ gl_CullDistance;" in crossgl


def test_hlsl_round_trip_spells_the_index(tmp_path):
    hlsl = _translate(tmp_path, VERTEX_HLSL, "clip.vert", "directx")

    assert re.search(r"float Upper\s*:\s*SV_ClipDistance1;", hlsl)
    assert re.search(r"float2 Lower\s*:\s*SV_ClipDistance;", hlsl)


def test_glsl_vertex_outputs_fill_the_elements_dxc_assigns(tmp_path):
    code = _translate(tmp_path, VERTEX_HLSL, "clip.vert", "opengl")

    # ``Lower`` (index 0) takes elements 0 and 1, ``Upper`` (index 1) element 2.
    assert "gl_ClipDistance[2] = Pos.z;" in code
    assert re.search(r"gl_ClipDistance\[0\] = (\w+)\[0\];", code)
    assert re.search(r"gl_ClipDistance\[1\] = (\w+)\[1\];", code)
    assert "gl_CullDistance[0] = Pos.w;" in code
    assert not re.search(r"\bout\b[^;]*\b(Lower|Upper|Cull)\b", code)
    _glslang(tmp_path, code, "vert")


def test_glsl_fragment_inputs_read_the_elements_dxc_assigns(tmp_path):
    code = _translate(tmp_path, FRAGMENT_HLSL, "clip.frag", "opengl")

    assert "vec2(gl_ClipDistance[0], gl_ClipDistance[1]).y" in code
    assert "gl_ClipDistance[2]" in code
    assert not re.search(r"\bin\b[^;]*\b(Lower|Upper)\b", code)
    _glslang(tmp_path, code, "frag")


def test_spirv_vertex_outputs_fill_one_sized_builtin_array(tmp_path):
    code = _translate(tmp_path, VERTEX_HLSL, "clip.vert", "vulkan")

    assert "OpCapability ClipDistance" in code
    assert "OpCapability CullDistance" in code
    clip = _spirv_element_stores(code, "ClipDistance")
    cull = _spirv_element_stores(code, "CullDistance")
    assert sorted(clip) == [0, 1, 2]
    assert sorted(cull) == [0]
    # Element 2 holds ``Upper``, a member extracted whole; elements 0 and 1 are components of ``Lower``.
    extracts = dict(re.findall(r"%(\w+) = OpCompositeExtract %\w+ %\w+ (\d+)", code))
    assert extracts[clip[0]] == "0" and extracts[clip[1]] == "1"
    clip_array = re.search(r"OpDecorate %(\w+) BuiltIn ClipDistance", code).group(1)
    pointer_type = re.search(rf"%{clip_array} = OpVariable %(\w+) Output", code).group(
        1
    )
    array_type = re.search(
        rf"%{pointer_type} = OpTypePointer Output %(\w+)", code
    ).group(1)
    length = re.search(rf"%{array_type} = OpTypeArray %\w+ %(\w+)", code).group(1)
    assert re.search(rf"%{length} = OpConstant %\w+ 3\b", code)
    assert "Location" not in "".join(
        line for line in code.splitlines() if "Lower" in line or "Upper" in line
    )
    _spirv_val(tmp_path, code)


def test_spirv_fragment_inputs_load_their_elements(tmp_path):
    code = _translate(tmp_path, FRAGMENT_HLSL, "clip.frag", "vulkan")

    assert "OpDecorate" in code and re.search(r"BuiltIn ClipDistance\b", code)
    variable = re.search(r"OpDecorate %(\w+) BuiltIn ClipDistance", code).group(1)
    assert re.search(rf"%\w+ = OpVariable %\w+ Input", code)
    assert len(re.findall(rf"OpAccessChain %\w+ %{variable} ", code)) == 3
    _spirv_val(tmp_path, code)


SCALAR_HLSL = """
struct VSOutput { float4 Pos : SV_POSITION; float Clip : SV_ClipDistance0; };
VSOutput VSMain(float4 pos : POSITION0)
{
    VSOutput output;
    output.Pos = pos;
    output.Clip = pos.x;
    return output;
}
"""


def test_metal_keeps_a_distance_that_no_fragment_shader_reads(tmp_path):
    source = SCALAR_HLSL + "float4 PSMain() : SV_Target { return 1; }"
    code = _translate(tmp_path, source, "clip.hlsl", "metal")

    assert "float Clip [[clip_distance]];" in code
    assert "user(clip" not in code


def _members(code, struct):
    body = re.search(rf"struct {struct} \{{(.*?)\n\}};", code, re.S).group(1)
    return [line.strip() for line in body.strip().splitlines()]


VARYINGS = [f"float clipDistance{index} [[user(clip{index})]];" for index in range(3)]


def test_metal_packs_the_distances_in_the_order_of_their_indices(tmp_path):
    source = VERTEX_HLSL.replace("float Cull : SV_CullDistance0;", "").replace(
        "output.Cull = input.Pos.w;", ""
    )
    code = _translate(tmp_path, source, "clip.vert.hlsl", "metal")

    # The fragment shader may be in another file, so the values are varyings too.
    assert _members(code, "VSOutputInterface") == [
        "float4 Pos [[position]];",
        "float3 Normal [[user(NORMAL0)]];",
        "float clipDistances [[clip_distance]][3];",
        *VARYINGS,
    ]
    for index, value in enumerate(("Lower[0]", "Lower[1]", "Upper")):
        assert f"stage_output.clipDistances[{index}] = output.{value};" in code
        assert f"stage_output.clipDistance{index} = output.{value};" in code
    compile_where_available(tmp_path, code)


def test_a_metal_fragment_function_reads_varyings(tmp_path):
    code = _translate(tmp_path, FRAGMENT_HLSL, "clip.frag.hlsl", "metal")

    assert "clip_distance" not in code
    assert _members(code, "PSInputFragmentInput") == [
        "float4 Pos [[position]];",
        "float3 Normal [[user(NORMAL0)]];",
        *VARYINGS,
    ]
    for index, value in enumerate(("Lower[0]", "Lower[1]", "Upper")):
        assert f"input.{value} = input_interface.clipDistance{index};" in code
    compile_where_available(tmp_path, code)


PARAMETERS_HLSL = """
float4 VSMain(float4 p : POSITION, out float2 b : SV_ClipDistance1, out float a : SV_ClipDistance0) : SV_Position
{
    b = p.xy;
    a = p.z;
    if (p.w > 2) return p * 2;
    return p;
}
float4 PSMain(float4 p : SV_Position, float2 b : SV_ClipDistance1, float a : SV_ClipDistance0) : SV_Target
{
    return float4(b, a, 1);
}
"""
GLSL_VERTEX = """#version 450
layout(location = 0) in vec4 p;
out float gl_ClipDistance[3];
void main() { gl_Position = p; for (int i = 0; i < 3; i++) gl_ClipDistance[i] = p[i]; }
"""
GLSL_FRAGMENT = """#version 450
in float gl_ClipDistance[3];
layout(location = 0) out vec4 color;
void main() { color = vec4(gl_ClipDistance[0], gl_ClipDistance[1], gl_ClipDistance[2], 1); }
"""
MESH_HLSL = """
struct Corner { float4 position : SV_Position; float2 a : SV_ClipDistance0; float b : SV_ClipDistance1; };
[outputtopology("triangle")] [numthreads(1, 1, 1)]
void main(out indices uint3 triangles[1], out vertices Corner corners[3]) {
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; i++) { Corner c; c.position = i; c.a = i; c.b = 1; corners[i] = c; }
    triangles[0] = uint3(0, 1, 2);
}
"""


@pytest.mark.parametrize(
    "name, source, clips, reads",
    [
        ("both.hlsl", PARAMETERS_HLSL, True, True),
        ("clip.vert", GLSL_VERTEX, True, False),
        ("clip.frag", GLSL_FRAGMENT, False, True),
        ("mesh.hlsl", MESH_HLSL, True, False),
    ],
)
def test_metal_stages_of_each_form_agree_on_the_varyings(
    tmp_path, name, source, clips, reads
):
    code = _translate(tmp_path, source, name, "metal", None)
    assert code.count("[[clip_distance]][3];") == clips
    for varying in VARYINGS:
        assert code.count(varying) == clips + reads
    compile_where_available(tmp_path, code)


def test_metal_programs_keep_their_own_form(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; float clip [[clip_distance]] [2]; };
vertex Out vs(uint i [[vertex_id]]) { Out o; o.position = float(i); o.clip[0] = o.clip[1] = 1; return o; }
"""
    code = _translate(tmp_path, source, "clip.metal", "metal", None)
    assert "float clip [[clip_distance]][2];" in code
    assert "user(clip" not in code


def test_metal_refuses_cull_distances(tmp_path):
    with pytest.raises(MetalVaryingLinkError, match="no cull distance attribute"):
        _translate(tmp_path, VERTEX_HLSL, "clip.vert", "metal")


CALL_RETURN_HLSL = """
struct VSOutput { float4 Pos : SV_POSITION; float2 Clip : SV_ClipDistance0; float3 N : NORMAL0; };
VSOutput make(float4 p) { VSOutput o; o.Pos = p; o.Clip = p.xy; o.N = p.xyz; return o; }
VSOutput main(float4 p : POSITION0) { return make(p); }
"""


def test_glsl_distance_parameters_fill_and_read_the_arrays(tmp_path):
    source = PARAMETERS_HLSL.replace(
        "out float a : SV_ClipDistance0",
        "out float a : SV_ClipDistance0, out float c : SV_CullDistance",
    ).replace("a = p.z;", "a = p.z; c = p.w;")
    vertex, fragment = source.split("float4 PSMain")

    code = _translate(tmp_path, vertex, "parameters.vert.hlsl", "opengl")
    stores = ("a", "b[0]", "b[1]")
    for index, value in enumerate(stores):
        # Both returns write them.
        assert code.count(f"gl_ClipDistance[{index}] = {value};") == 2
    assert code.count("gl_CullDistance[0] = c;") == 2
    _glslang(tmp_path, code, "vert")

    code = _translate(
        tmp_path, "float4 PSMain" + fragment, "parameters.frag.hlsl", "opengl"
    )
    for index, value in enumerate(stores):
        assert f"{value} = gl_ClipDistance[{index}];" in code
    _glslang(tmp_path, code, "frag")


def test_glsl_entry_returning_a_call_copies_every_output(tmp_path):
    # ``void main()`` cannot return the structure, so each member is copied to its output.
    code = _translate(tmp_path, CALL_RETURN_HLSL, "call.vert", "opengl")
    body = code[code.index("void main()") :]

    local = re.search(r"VSOutput (\w+) = make\(p\);", body).group(1)
    assert f"gl_Position = {local}.Pos;" in body
    assert re.search(rf"\bN = {local}\.N;", body)
    assert re.search(r"gl_ClipDistance\[1\] = \w+\[1\];", body)
    assert body.index(f"= {local}.Pos;") < body.index("gl_ClipDistance[0]")
    _glslang(tmp_path, code, "vert")


STANDALONE_CGL = """shader Clip {
    struct VertexInput { vec4 pos; }
    struct VertexOutput {
        vec4 pos @gl_Position;
        float distance @gl_ClipDistance;
    }
    vertex {
        VertexOutput main(VertexInput input) {
            VertexOutput output;
            output.pos = input.pos;
            output.distance = input.pos.x;
            return output;
        }
    }
}
"""


def test_standalone_crossgl_clip_distance_only_clips(tmp_path):
    code = _translate(tmp_path, STANDALONE_CGL, "clip.cgl", "metal", None)
    assert "float distance [[clip_distance]];" in code
    assert "output.distance = input.pos.x;" in code
    assert "user(clip" not in code
    compile_where_available(tmp_path, code)


def test_saved_metal_clip_array_keeps_its_vertex_interface(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct In { float4 p [[attribute(0)]]; };
struct Out { float4 p [[position]]; float clip [[clip_distance]] [2]; };
vertex Out vs(In v [[stage_in]]) {
    Out o; o.p = v.p; o.clip[0] = v.p.x; o.clip[1] = v.p.y; return o;
}
"""
    saved = _translate(tmp_path, source, "clip.metal", "cgl", None)
    code = _translate(tmp_path, saved, "clip.cgl", "metal", None)
    assert code == _translate(tmp_path, source, "clip.metal", "metal", None)
    assert "float clip [[clip_distance]][2];" in code
    assert "user(clip" not in code
    compile_where_available(tmp_path, code)


@pytest.mark.parametrize(
    "name, source, count",
    [("clip.hlsl", SCALAR_HLSL, 1), ("clip.vert", GLSL_VERTEX, 3)],
)
def test_saved_vertex_output_can_still_feed_a_separate_fragment(
    tmp_path, name, source, count
):
    saved = _translate(tmp_path, source, name, "cgl", None)
    code = _translate(tmp_path, saved, "clip.cgl", "metal", None)
    assert code == _translate(tmp_path, source, name, "metal", None)
    assert code.count("[[clip_distance]]") == 1
    assert code.count("[[user(clip") == count
    compile_where_available(tmp_path, code)


def test_crossgl_clip_link_is_explicit_and_consumed(tmp_path):
    linked = "#pragma cgl_clip_varyings\n" + STANDALONE_CGL
    metal = _translate(tmp_path, linked, "linked.cgl", "metal", None)
    assert "float clipDistances [[clip_distance]][1];" in metal
    assert "float clipDistance0 [[user(clip0)]];" in metal
    assert "stage_output.clipDistance0 = output.distance;" in metal
    assert "cgl_clip_varyings" not in metal
    compile_where_available(tmp_path, metal)
    for target in ("opengl", "directx", "vulkan"):
        code = _translate(tmp_path, linked, "linked.cgl", target, None)
        assert code == _translate(tmp_path, STANDALONE_CGL, "clip.cgl", target, None)


def test_crossgl_clip_reader_needs_no_separate_link_request(tmp_path):
    saved = _translate(tmp_path, PARAMETERS_HLSL, "clip.hlsl", "cgl", None)
    assert "cgl_clip_varyings" not in saved
    code = _translate(tmp_path, saved, "clip.cgl", "metal", None)
    for varying in VARYINGS:
        assert code.count(varying) == 2
    compile_where_available(tmp_path, code)


def test_clip_spelling_outside_a_stage_output_does_not_request_a_link(tmp_path):
    source = SCALAR_HLSL.replace("SV_ClipDistance0", "TEXCOORD0").replace(
        "Clip", "gl_ClipDistanceScale"
    )
    saved = _translate(tmp_path, source, "scale.hlsl", "cgl", None)
    assert "gl_ClipDistanceScale" in saved
    assert "cgl_clip_varyings" not in saved
