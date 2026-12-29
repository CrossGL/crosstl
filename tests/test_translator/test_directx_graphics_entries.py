"""Graphics entries must agree between HLSL reflection and the project DXC checks."""

import pytest

from crosstl.project import ProjectConfig, pipeline, translate_project
from crosstl.project.host_reflection import reflect_target_host_interface

FRAGMENTS = """#include <metal_stdlib>
using namespace metal;
fragment float4 warm(float4 p [[position]]) { return p; }
fragment float4 cold(float4 p [[position]]) { return p * 2.0; }
"""

COLLISION = """shader Collision {
    vec4 PSMain(vec2 uv) { return vec4(uv, 0.0, 1.0); }
    fragment {
        vec4 main(vec2 uv @ TEXCOORD0) @ SV_Target { return PSMain(uv); }
    }
}
"""


@pytest.mark.parametrize(
    "filename,source,expected",
    [
        ("colors.metal", FRAGMENTS, ["PSMain", "PSMain_2"]),
        ("collision.cgl", COLLISION, ["PSMain_2"]),
    ],
)
def test_project_and_host_select_every_fragment_entry(
    tmp_path, filename, source, expected
):
    (tmp_path / filename).write_text(source)
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=(filename,),
        targets=("directx",),
        output_dir="out",
    )
    report = translate_project(config, format_output=False, validate=True).to_json()
    assert report["summary"]["translatedCount"] == 1
    (artifact,) = report["artifacts"]
    path = tmp_path / artifact["path"]
    interface = reflect_target_host_interface(path, target="directx")
    assert interface["entryPoints"] == [
        {"name": name, "stage": "fragment", "executionConfig": {}} for name in expected
    ]
    for metadata in (artifact, {"hostInterface": interface}):
        assert pipeline._directx_dxc_entry_profiles(path, artifact=metadata) == tuple(
            (name, "ps_6_0") for name in expected
        )
    selected = {"entryProfiles": [{"entry": "PSMain_2", "profile": "ps_6_6"}]}
    assert pipeline._directx_dxc_entry_profiles(path, artifact=selected) == (
        ("PSMain_2", "ps_6_6"),
    )


def test_stage_markers_are_bound_to_a_unique_definition(tmp_path):
    path = tmp_path / "stages.hlsl"
    path.write_text("""// Vertex Shader
float4 VSMain() : SV_Position { return 0; }
// Fragment Shader
float4 PSMain() : SV_Target { return 0; }
// Vertex Shader
float4 VSMain_2() : SV_Position { return 1; }
// Fragment Shader
[earlydepthstencil]
float4 PSMain_10() : SV_Target { return 1; }
""")
    expected = ["VSMain", "PSMain", "VSMain_2", "PSMain_10"]
    reflected = reflect_target_host_interface(path, target="directx")
    assert [entry["name"] for entry in reflected["entryPoints"]] == expected
    assert [name for name, _ in pipeline._directx_dxc_entry_profiles(path)] == expected


@pytest.mark.parametrize(
    "helper",
    [
        "float4 PSMain_2(float4 p) { return p; }",
        "/*\n// Fragment Shader\nfloat4 PSMain_2() : SV_Target { return 1; }\n*/",
        "// Fragment Shader\nfloat4 PSMain_2(float2 uv);",
        "// Fragment Shader\nfloat4 VSMain_2(float4 p) { return p; }",
        "// Fragment Shader\nfloat4 PSMain_2(float4 p) { return p; }\nfloat PSMain_2(float p) { return p; }",
    ],
)
def test_a_numbered_helper_is_not_an_entry(tmp_path, helper):
    path = tmp_path / "helpers.hlsl"
    path.write_text(
        f"// Fragment Shader\nfloat4 PSMain() : SV_Target {{ return 1; }}\n{helper}\n"
    )
    reflected = reflect_target_host_interface(path, target="directx")
    assert [entry["name"] for entry in reflected["entryPoints"]] == ["PSMain"]
    assert pipeline._directx_dxc_entry_profiles(path) == (("PSMain", "ps_6_0"),)
