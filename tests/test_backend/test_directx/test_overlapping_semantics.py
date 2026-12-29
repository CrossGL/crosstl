"""Stage structures whose semantics overlap are written for Vulkan, which links the stages by location."""

import shutil
import subprocess

import pytest

import crosstl

COUNTED = """
struct V {
    float4 position : SV_Position;
    float3 normal : NORMAL0;
    float3 colours[2] : TEXCOORD2;
    float3 view : TEXCOORD3;
};
"""
NUMBERED = """
struct V {
    float4 position : SV_Position;
    [[vk::location(0)]] float3 normal : VECTOR0;
    [[vk::location(1)]] float4x4 first : MATRIX0;
    [[vk::location(5)]] float4x4 view : MATRIX1;
};
"""
MAIN = {
    "vertex": (
        """
cbuffer Scene : register(b0) { float4 value; };
V main(uint id : SV_VertexID) {
    V v = (V)0;
    v.normal = value.xyz;
    v.view = USE;
    return v;
}"""
    ),
    "out": (
        """
cbuffer Scene : register(b0) { float4 value; };
void main(uint id : SV_VertexID, out V v) {
    v = (V)0;
    v.view = USE;
}"""
    ),
    "fragment": "float4 main(V v) : SV_Target { return float4(v.normal + VIEW, 1); }",
}
CHECKS = {
    "directx": (".hlsl", "dxc -T {profile}_6_0 -E {entry} {path}"),
    "opengl": (".{stage}", "glslangValidator {path}"),
    "vulkan": (".spvasm", "spirv-as --target-env vulkan1.1 -o {path}.spv {path}"),
}


def translate(tmp_path, source, backend):
    path = tmp_path / "shader.hlsl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def program(stage, structure):
    counted = structure is COUNTED
    main = MAIN[stage].replace(
        "USE", "value.www" if counted else "float4x4(value, value, value, value)"
    )
    return structure + main.replace("VIEW", "v.view" if counted else "v.view[1].xyz")


def test_members_are_counted_as_in_dxc(tmp_path):
    crossgl = translate(tmp_path, program("vertex", COUNTED), "cgl")
    assert "vec3 normal @location(0);" in crossgl
    assert "vec3 colours[2] @location(1);" in crossgl
    assert "vec3 view @location(3);" in crossgl
    assert "vec4 position @ gl_Position;" in crossgl


def test_members_keep_their_vulkan_locations(tmp_path):
    hlsl = translate(tmp_path, program("vertex", NUMBERED), "directx")
    assert "float3 normal: TEXCOORD0;" in hlsl
    assert "float4x4 first: TEXCOORD1;" in hlsl
    assert "float4x4 view: TEXCOORD5;" in hlsl


def test_semantics_without_an_overlap_stay(tmp_path):
    source = program("vertex", COUNTED).replace("TEXCOORD3", "TEXCOORD4")
    crossgl = translate(tmp_path, source, "cgl")
    assert "vec3 colours[2] @ TexCoord2;" in crossgl
    assert "vec3 view @ TexCoord4;" in crossgl


def test_metal_zeroes_every_element_of_an_array_member(tmp_path):
    metal = translate(tmp_path, program("vertex", COUNTED), "metal")
    zero = "float3(0.0)"
    assert f"V{{float4(0.0), {', '.join([zero] * 4)}}}" in metal


@pytest.mark.parametrize("backend", list(CHECKS))
@pytest.mark.parametrize("structure", [COUNTED, NUMBERED], ids=["counted", "numbered"])
@pytest.mark.parametrize("stage", list(MAIN))
def test_output_compiles(tmp_path, stage, structure, backend):
    code = translate(tmp_path, program(stage, structure), backend)
    extension, command = CHECKS[backend]
    fragment = stage == "fragment"
    path = tmp_path / f"out{extension}".format(stage="frag" if fragment else "vert")
    path.write_text(code, encoding="utf-8")
    command = command.format(
        path=path,
        profile="ps" if fragment else "vs",
        entry="PSMain" if fragment else "VSMain",
    ).split()
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    ran = subprocess.run(command, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout + ran.stderr + code
    if backend == "vulkan" and shutil.which("spirv-val"):
        ran = subprocess.run(
            ["spirv-val", "--target-env", "vulkan1.1", f"{path}.spv"],
            capture_output=True,
            text=True,
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr + code
