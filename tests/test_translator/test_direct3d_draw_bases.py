"""Vertex and instance indices that include the draw's base, in HLSL and Slang output that reads the base."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.project.directx_toolchain import dxc_profile_for_source

METAL = """#include <metal_stdlib>
using namespace metal;
struct VOut { float4 position [[position]]; };
vertex VOut vmain(uint vid [[vertex_id]], uint iid [[instance_id]],
                  uint base [[base_vertex]], uint first [[base_instance]]) {
    VOut out;
    out.position = float4(vid - base, iid - first, vid, iid);
    return out;
}
"""
GLSL = """#version 460
void main() {
    gl_Position = vec4(gl_VertexID - gl_BaseVertex, gl_InstanceID, gl_BaseInstance, 1);
}
"""
VULKAN = """#version 460
void main() { gl_Position = vec4(gl_VertexIndex, gl_InstanceIndex, gl_BaseInstance, 1); }
"""
NO_BASE = """#version 460
void main() { gl_Position = vec4(gl_VertexIndex, gl_InstanceIndex, 0, 1); }
"""
HLSL = """
struct Input { uint id : SV_VertexID; int base : SV_StartVertexLocation; };
float4 main(Input input, uint i : SV_InstanceID) : SV_Position {
    return float4(input.id, input.base, i, 1);
}
"""
VERTEX_SUM = r"(\w*[vV]ertex\w*|vid_index)\)? \+ (?:uint\()?(\w*[bB]ase\w*)"


def translate(tmp_path, source, name, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def compile_hlsl(tmp_path, code, expected="vs_6_8"):
    profile = dxc_profile_for_source("vs_6_0", code)
    assert profile == expected
    if shutil.which("dxc") is None:
        pytest.skip("dxc is not installed")
    path = tmp_path / "out.hlsl"
    path.write_text(code)
    result = subprocess.run(
        ["dxc", "-T", profile, "-E", "VSMain", str(path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["directx", "slang"])
@pytest.mark.parametrize(
    "source, name",
    [(METAL, "in.metal"), (GLSL, "in.vert"), (VULKAN, "in.vert")],
    ids=["metal", "opengl", "vulkan"],
)
def test_index_adds_the_base_vertex_the_shader_can_read(
    source, name, backend, tmp_path
):
    code = translate(tmp_path, source, name, backend)
    assert "SV_StartVertexLocation" in code
    assert re.search(VERTEX_SUM, code), code
    if backend == "directx":
        compile_hlsl(tmp_path, code)


def test_metal_instance_index_adds_the_base_instance(tmp_path):
    code = translate(tmp_path, METAL, "in.metal", "directx")
    assert "uint iid = (iid_index + uint(first));" in code
    compile_hlsl(tmp_path, code)


def test_opengl_instance_id_already_excludes_the_base(tmp_path):
    code = translate(tmp_path, GLSL, "in.vert", "directx")
    assert not re.search(r"InstanceID\w*\)* \+", code)


def test_shader_without_draw_bases_keeps_the_lower_shader_model(tmp_path):
    code = translate(tmp_path, NO_BASE, "in.vert", "directx")
    assert "SV_VertexID" in code and "SV_InstanceID" in code
    assert "SV_Start" not in code
    compile_hlsl(tmp_path, code, "vs_6_0")


def test_direct3d_indices_round_trip_unchanged(tmp_path):
    code = translate(tmp_path, HLSL, "in.hlsl", "directx")
    assert "input.id +" not in code
    assert "SV_StartVertexLocation" in code
    compile_hlsl(tmp_path, code)


PROFILE = "directx-12-draw-bases"
CGL = """shader Draw {
    vertex {
        vec4 main() @ gl_Position {
            return vec4(float(gl_VertexIndex), float(gl_InstanceIndex), 0.0, 1.0);
        }
    }
}"""
METAL_INDICES = """#include <metal_stdlib>
using namespace metal;
struct VOut { float4 position [[position]]; };
vertex VOut vmain(uint vid [[vertex_id]], uint iid [[instance_id]]) {
    VOut out;
    out.position = float4(vid, iid, 0, 1);
    return out;
}
"""


@pytest.mark.parametrize(
    "source,name", [(NO_BASE, "vk.vert"), (METAL_INDICES, "in.metal"), (CGL, "in.cgl")]
)
def test_profile_adds_missing_bases_once(source, name, tmp_path):
    code = translate(tmp_path, source, name, PROFILE)
    for semantic in (
        "VertexID",
        "InstanceID",
        "StartVertexLocation",
        "StartInstanceLocation",
    ):
        assert code.count("SV_" + semantic) == 1
    assert re.search(VERTEX_SUM, code), code
    assert re.search(
        r"(\w*[iI]nstance\w*|iid_index)\)? \+ (?:uint\()?(\w*[bB]ase\w*)", code
    )
    compile_hlsl(tmp_path, code)


def test_profile_keeps_opengl_instance_relative(tmp_path):
    source = NO_BASE.replace("gl_VertexIndex", "gl_VertexID").replace(
        "gl_InstanceIndex", "gl_InstanceID"
    )
    code = translate(tmp_path, source, "gl.vert", PROFILE)
    assert "SV_StartInstanceLocation" not in code
    assert "SV_InstanceID" in code
    assert re.search(VERTEX_SUM, code)
    compile_hlsl(tmp_path, code)


def test_profile_leaves_relative_direct3d_inputs_alone(tmp_path):
    source = """
    float4 main(uint v : SV_VertexID, uint i : SV_InstanceID) : SV_Position {
        return float4(v, i, 0, 1);
    }
    """
    code = translate(tmp_path, source, "relative.hlsl", PROFILE)
    assert "SV_VertexID" in code and "SV_InstanceID" in code
    assert "SV_Start" not in code
    compile_hlsl(tmp_path, code, "vs_6_0")


def test_profile_accepts_shaders_already_reading_the_bases(tmp_path):
    code = translate(tmp_path, METAL, "explicit.metal", PROFILE)
    assert code == translate(tmp_path, METAL, "explicit.metal", "directx")
    compile_hlsl(tmp_path, code)


def test_profile_reaches_helpers_and_only_adds_the_needed_base(tmp_path):
    source = """#version 460
    int id() { return gl_VertexIndex; }
    void main() { gl_Position = vec4(id(), 0, 0, 1); }
    """
    code = translate(tmp_path, source, "helper.vert", PROFILE)
    assert "SV_StartInstanceLocation" not in code
    assert "SV_InstanceID" not in code
    assert code.index("SV_VertexID") < code.index("SV_StartVertexLocation")
    compile_hlsl(tmp_path, code)


def test_profile_accepts_raw_ast_without_changing_other_generators(tmp_path):
    from crosstl.translator import parse
    from crosstl.translator.codegen import get_codegen
    from crosstl.translator.semantics import apply_rule_carrying
    from crosstl.translator.semantics.direct3d_draw_bases import (
        DrawBaseUnsupportedError,
    )

    ast = parse(CGL)
    generator = get_codegen(PROFILE)
    assert generator.target_profile == "dx12"
    code = generator.generate_stage(ast, "vertex")
    assert "SV_StartVertexLocation" in code and "SV_StartInstanceLocation" in code
    assert "SV_Start" not in get_codegen("directx-12").generate_stage(ast, "vertex")
    apply_rule_carrying(ast, "cgl", "directx")
    with pytest.raises(DrawBaseUnsupportedError, match="before lowering"):
        generator.generate(ast)
    compile_hlsl(tmp_path, code)


@pytest.mark.parametrize("workers", [1, 2])
def test_project_keeps_draw_profile_out_of_other_targets(tmp_path, workers):
    import json

    from crosstl.project import (
        ProjectConfig,
        translate_project,
        validate_project_report,
    )

    (tmp_path / "test.cgl").write_text(CGL, encoding="utf-8")
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=("*.cgl",),
        targets=(PROFILE, "vulkan"),
        output_dir="out",
    )
    report = translate_project(config, format_output=False, max_workers=workers)
    path = tmp_path / "report.json"
    report.write_json(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["summary"]["translatedCount"] == 2, payload["diagnostics"]
    artifacts = {a["target"]: a for a in payload["artifacts"]}
    assert "targetProfile" not in artifacts["vulkan"]["provenance"]
    dx = artifacts["directx"]
    assert dx["provenance"]["targetProfile"] == PROFILE
    code = (tmp_path / dx["path"]).read_text(encoding="utf-8")
    assert "SV_StartVertexLocation" in code and "SV_StartInstanceLocation" in code
    assert validate_project_report(path)["success"]
    dx["provenance"]["targetProfile"] = "vulkan-khr-cooperative-matrix"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert not validate_project_report(path)["success"]


def test_project_keeps_different_draw_profiles_from_overwriting_each_other(tmp_path):
    from crosstl.project import ProjectConfig, translate_project

    (tmp_path / "test.cgl").write_text(CGL, encoding="utf-8")
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=("*.cgl",),
        targets=(PROFILE, "directx"),
        output_dir="out",
    )
    with pytest.raises(ValueError, match="one DirectX profile"):
        translate_project(config)


def test_draw_profile_in_runtime_loader(tmp_path):
    import json

    from crosstl.project import (
        ProjectConfig,
        build_runtime_artifact_manifest,
        build_runtime_loader_manifest,
        build_runtime_package,
        translate_project,
    )

    (tmp_path / "example.cgl").write_text(CGL, encoding="utf-8")
    config = ProjectConfig(
        root=tmp_path, include_patterns=("*.cgl",), targets=(PROFILE,), output_dir="out"
    )
    report = translate_project(config, format_output=False)
    path = tmp_path / "report.json"
    report.write_json(path)
    manifest = build_runtime_artifact_manifest(path)
    assert manifest["success"], manifest.get("diagnostics")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    package = tmp_path / "pack"
    build_runtime_package(manifest_path, package)
    loader = build_runtime_loader_manifest(package / "runtime-package.json")
    steps = loader["loadUnits"][0]["loadSteps"]
    metadata = steps[0]["metadata"]
    assert metadata["targetProfiles"] == ["directx-12"]
    assert metadata["minimumShaderModel"] == "6.8"
    assert metadata["entryProfiles"] == [{"entry": "VSMain", "profile": "vs_6_8"}]
    command_input = steps[-1]["metadata"]["commandInput"]
    assert command_input["commands"][0][1:3] == ["-T", "vs_6_8"]


@pytest.mark.parametrize(
    "source, name, environment",
    [
        (NO_BASE, "indices.vert", "vulkan1.1"),
        (GLSL, "gl.vert", "vulkan1.3"),
        (VULKAN, "vk.vert", "vulkan1.3"),
        (HLSL, "input.hlsl", "vulkan1.3"),
        (METAL, "input.metal", "vulkan1.3"),
    ],
)
def test_dxc_can_lower_indices_with_nonzero_base_flags(
    tmp_path, source, name, environment
):
    if not (shutil.which("dxc") and shutil.which("spirv-val")):
        pytest.skip("needs DXC and SPIR-V validation")
    code = translate(tmp_path, source, name, PROFILE)
    path = tmp_path / "out.hlsl"
    path.write_text(code, encoding="utf-8")
    output = tmp_path / "out.spv"
    result = subprocess.run(
        [
            "dxc",
            "-T",
            "vs_6_8",
            "-E",
            "VSMain",
            "-spirv",
            f"-fspv-target-env={environment}",
            "-fvk-support-nonzero-base-vertex",
            "-fvk-support-nonzero-base-instance",
            "-Fo",
            str(output),
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run(["spirv-val", "--target-env", environment, str(output)], check=True)
