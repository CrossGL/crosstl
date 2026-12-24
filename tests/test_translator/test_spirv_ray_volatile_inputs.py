"""Built-in inputs that change while a ray stage runs are decorated ``Volatile`` in SPIR-V.

Without the Vulkan memory model, Vulkan requires the decoration on ``RayTmaxKHR`` in an intersection shader and on the
subgroup built-ins in every ray stage but any-hit (VUID-StandaloneSpirv-VulkanMemoryModel-04678). glslang writes it in
the same places.
"""

import re

import pytest

import crosstl
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from tests.test_translator.test_spirv_ray_builtins import _spirv_val

DATA = {
    "rgen": "layout(location = 0) rayPayloadEXT vec4 data;",
    "rint": "hitAttributeEXT vec4 data;",
    "rahit": "layout(location = 0) rayPayloadInEXT vec4 data;",
    "rchit": "layout(location = 0) rayPayloadInEXT vec4 data;",
    "rmiss": "layout(location = 0) rayPayloadInEXT vec4 data;",
    "rcall": "layout(location = 0) callableDataInEXT vec4 data;",
}
SUBGROUP_INPUTS = {
    "gl_SubgroupSize": "SubgroupSize",
    "gl_SubgroupInvocationID": "SubgroupLocalInvocationId",
    "gl_SubgroupEqMask.x": "SubgroupEqMask",
    "gl_SubgroupGeMask.x": "SubgroupGeMask",
    "gl_SubgroupGtMask.x": "SubgroupGtMask",
    "gl_SubgroupLeMask.x": "SubgroupLeMask",
    "gl_SubgroupLtMask.x": "SubgroupLtMask",
}


def _translate(tmp_path, source, name, source_backend):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), backend="vulkan", source_backend=source_backend, format_output=False
    )


def _glsl(tmp_path, stage, values, helper=""):
    body = " ".join(f"data.x += float({value});" for value in values)
    source = f"""#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require
{DATA[stage]}
{helper}
void main() {{ data = vec4(0.0); {body} }}
"""
    return _translate(tmp_path, source, f"stage.{stage}", "opengl")


def _volatile(code):
    """The BuiltIn names of the variables decorated ``Volatile``, each of them once."""
    names = dict(re.findall(r"OpDecorate (%\w+) BuiltIn (\w+)", code))
    decorated = re.findall(r"OpDecorate (%\w+) Volatile", code)
    assert len(decorated) == len(set(decorated))
    return {names[variable] for variable in decorated}


@pytest.mark.parametrize("stage", DATA)
def test_subgroup_inputs(tmp_path, stage):
    code = _glsl(tmp_path, stage, SUBGROUP_INPUTS)
    expected = set() if stage == "rahit" else set(SUBGROUP_INPUTS.values())
    assert _volatile(code) == expected
    _spirv_val(tmp_path, code)


@pytest.mark.parametrize("stage", ["rint", "rahit", "rchit", "rmiss"])
def test_the_ray_length_changes_only_in_an_intersection_shader(tmp_path, stage):
    code = _glsl(tmp_path, stage, ["gl_RayTmaxEXT", "gl_RayTminEXT"])
    assert _volatile(code) == ({"RayTmaxKHR"} if stage == "rint" else set())
    _spirv_val(tmp_path, code)


def test_the_processor_and_warp_a_ray_shader_runs_on(tmp_path):
    extension = "#extension GL_NV_shader_sm_builtins : require"
    values = ["gl_SMIDNV", "gl_WarpIDNV", "gl_SMCountNV", "gl_WarpsPerSMNV"]
    code = _glsl(tmp_path, "rgen", values, extension)
    assert _volatile(code) == {"SMIDNV", "WarpIDNV"}
    _spirv_val(tmp_path, code)


def test_an_input_only_a_helper_function_reads(tmp_path):
    helper = "float reach() { return gl_RayTmaxEXT * 0.5; }"
    code = _glsl(tmp_path, "rint", ["reach()"], helper)
    assert _volatile(code) == {"RayTmaxKHR"}
    _spirv_val(tmp_path, code)


def test_hlsl_wave_intrinsics_in_a_ray_generation_shader(tmp_path):
    source = """
RWStructuredBuffer<uint> lanes : register(u0);

[shader("raygeneration")]
void main()
{
    lanes[DispatchRaysIndex().x] = WaveGetLaneIndex() + WaveGetLaneCount();
}
"""
    code = _translate(tmp_path, source, "lanes.hlsl", "directx")
    assert _volatile(code) == {"SubgroupLocalInvocationId", "SubgroupSize"}
    _spirv_val(tmp_path, code)


def test_other_stages_are_not_decorated(tmp_path):
    source = """#version 460
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer Lanes { uint lanes[]; };
void main() { lanes[gl_LocalInvocationIndex] = gl_SubgroupInvocationID + gl_SubgroupSize; }
"""
    code = _translate(tmp_path, source, "lanes.comp", "opengl")
    assert "BuiltIn SubgroupSize" in code
    assert _volatile(code) == set()


def test_an_input_two_stages_share_is_decorated_once(tmp_path):
    source = """
struct Attributes { float2 bary; };
struct Payload { float4 color; };

[shader("anyhit")]
void any_main(inout Payload payload, in Attributes attribs)
{
    payload.color = RayTCurrent().xxxx;
}

[shader("intersection")]
void box_main()
{
    Attributes attribs;
    attribs.bary = RayTCurrent().xx;
    ReportHit(RayTCurrent() * 0.5, 0, attribs);
}
"""
    code = _translate(tmp_path, source, "box.hlsl", "directx")
    assert code.count("BuiltIn RayTmaxKHR") == 1
    assert _volatile(code) == {"RayTmaxKHR"}
    _spirv_val(tmp_path, code)


def test_the_vulkan_memory_model_does_not_allow_the_decoration():
    source = """
shader Matrices {
    RWStructuredBuffer<float> values @register(u0);

    ray_generation {
        void main() {
            CooperativeMatrix<float, 8, 8, subgroup, matrix_a, unspecified> tile;
            values[0] = float(gl_SubgroupSize);
        }
    }
}
"""
    generator = VulkanSPIRVCodeGen(target_profile="vulkan-khr-cooperative-matrix")
    code = generator.generate(Parser(Lexer(source).tokens).parse())
    assert "OpEntryPoint RayGenerationKHR" in code
    assert "OpMemoryModel Logical Vulkan" in code
    assert "BuiltIn SubgroupSize" in code
    assert _volatile(code) == set()
