"""Built-ins that Slang output reads through inline SPIR-V, and the ones a GLSL vertex shader writes for each triangle."""

import pytest

import crosstl
from tools.coverage import validators

READ = """#version 460
EXTENSION
layout(location = 0) out vec4 c;
TYPE value() { return NAME; }
void main() { c = vec4(float(NAME PART)) + vec4(value()PART); }
"""
WRITTEN = """#version 460
#extension GL_ARB_shader_viewport_layer_array : require
#extension GL_EXT_fragment_shading_rate : require
layout(location = 0) out vec2 uv;
void main() {
    gl_Position = vec4(gl_VertexIndex);
    uv = vec2(1);
    gl_Layer = gl_InstanceIndex;
    gl_Layer += 1;
    gl_ViewportIndex = gl_Layer & 1;
    RATE
}
"""
RATE = "gl_PrimitiveShadingRateEXT = gl_ShadingRateFlag2VerticalPixelsEXT | gl_ShadingRateFlag2HorizontalPixelsEXT;"


def _translate(tmp_path, name, source, target):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _accepted(code, language, stage, tool):
    if not validators.command(tool):
        pytest.skip(f"{tool} is not installed")
    result = validators.validate(language, code, stage)
    assert result.accepted, result.log


@pytest.mark.parametrize(
    "name, declared, extension, loaded",
    [
        ("gl_SamplePosition", "vec2", None, "SamplePosition:float2"),
        (
            "gl_FragSizeEXT",
            "ivec2",
            "GL_EXT_fragment_invocation_density",
            "FragSizeEXT:int2",
        ),
        ("gl_DeviceIndex", "int", "GL_EXT_device_group", "DeviceIndex:int"),
        ("gl_SMIDNV", "uint", "GL_NV_shader_sm_builtins", "SMIDNV:uint"),
        (
            "gl_BaryCoordPullModelAMD",
            "vec3",
            "GL_AMD_shader_explicit_vertex_parameter",
            "BaryCoordPullModelAMD:float3",
        ),
    ],
)
def test_slang_loads_built_ins_without_a_system_value(
    tmp_path, name, declared, extension, loaded
):
    source = READ.replace("NAME", name).replace("TYPE", declared)
    source = source.replace("PART", ".x" if "vec" in declared else "")
    source = source.replace(
        "EXTENSION", f"#extension {extension} : require" if extension else ""
    )
    code = _translate(tmp_path, "s.frag", source, "slang")
    assert code.count(f"OpLoad builtin({loaded})") == 1
    _accepted(code, "slang", "fragment", "slangc")


@pytest.mark.parametrize(
    "target, language, tool, layer",
    [
        ("directx", "hlsl", "dxc", "uint gl_Layer: SV_RenderTargetArrayIndex"),
        ("slang", "slang", "slangc", "int gl_Layer : SV_RenderTargetArrayIndex"),
        ("metal", "metal", "xcrun", "uint gl_Layer [[render_target_array_index]]"),
        ("vulkan", "spirv", "spirv-val", "BuiltIn Layer"),
        ("opengl", "glsl", "glslangValidator", "gl_Layer += 1"),
    ],
)
def test_a_vertex_shader_chooses_the_layer_and_the_viewport(
    tmp_path, target, language, tool, layer
):
    rate = "" if target == "metal" else RATE
    code = _translate(tmp_path, "s.vert", WRITTEN.replace("RATE", rate), target)
    assert layer.replace(" :", ":") in code.replace(" :", ":")
    if target in ("directx", "slang"):
        assert "SV_ShadingRate" in code
    _accepted(code, language, "vertex", tool)


def test_metal_has_no_shading_rate_for_a_primitive(tmp_path):
    with pytest.raises(Exception, match="gl_PrimitiveShadingRateEXT"):
        _translate(tmp_path, "s.vert", WRITTEN.replace("RATE", RATE), "metal")


def test_a_uint_assignment_still_reads_the_warp_input(tmp_path):
    source = """shader Probe {
        compute {
            buffer uint values[];
            @workgroup_size(1, 1, 1)
            void main() {
                uint slot;
                slot = gl_WarpIDNV;
                values[0] = slot;
            }
        }
    }"""
    code = _translate(tmp_path, "probe.cgl", source, "slang")
    assert code.count("OpLoad builtin(WarpIDNV:uint)") == 1
    assert "slot = cgl_WarpIDNV();" in code
    _accepted(code, "slang", "compute", "slangc")
