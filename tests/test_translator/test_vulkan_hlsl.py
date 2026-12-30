"""DXC's SPIR-V output can consume rasterized point coordinates. DXIL cannot."""

import json
import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.project.directx_toolchain import (
    directx_target_profiles_for_source,
    dxc_compiler_arguments_for_source,
    dxc_validation_arguments_for_source,
)
from crosstl.translator.semantics.builtin_values import BuiltinValueUnsupportedError

PROFILE = "hlsl-vulkan"
FRAGMENT = """#version 450
layout(location=0) out vec4 color;
vec2 sprite() { return gl_PointCoord; }
void main() { color = vec4(sprite(), 0.375, 1.); }
"""
VERTEX = """#version 450
void main() {
    gl_Position = vec4(-0.125, 0.25, 0.5, 1.);
    gl_PointSize = 4.;
}
"""
POINTS = """shader Points {
    struct Input { vec2 uv @builtin(point_coord); float weight @location(1); };
    struct Color { vec4 rgba @gl_FragColor; };
    fragment {
        Color main(Input pixel) {
            float pixel_uv = pixel.weight;
            Color outColor;
            outColor.rgba = vec4(pixel.uv, pixel_uv, 1.);
            return outColor;
        }
    }
}
"""
SINGLE = """shader Points {
    struct Color { vec4 rgba @gl_FragColor; };
    fragment {
        Color main(vec2 pc @gl_PointCoord) {
            Color color;
            color.rgba = vec4(pc, 0.5, 1.);
            return color;
        }
    }
}
"""


VARYINGS = """shader Sprite {
    vertex {
        vec3 color @input @location(3);
        vec2 pos @input @location(0);
        vec4 position @output @gl_Position;
        float size @output @gl_PointSize;
        void main() { position = vec4(pos, 0., 1.); size = color.x; }
    }
}
"""
SPRITE = """shader Sprite {
    fragment {
        vec2 uv @input @gl_PointCoord;
        vec4 color @output @location(0);
        void main() { color = vec4(uv, 0., 1.); }
    }
}
"""
GROUPS = """#version 450
layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer Output { uint values[]; };
uvec3 counts() { return gl_NumWorkGroups; }
void main() { values[gl_GlobalInvocationID.x] = counts().y; }
"""


VS = """shader Sprite {
    struct Out { vec4 pos @gl_Position; float size @gl_PointSize; };
    vertex {
        Out main() {
            Out result;
            result.pos = vec4(0., 0., 0., 1.);
            result.size = 4.;
            return result;
        }
    }
}
"""


@pytest.mark.parametrize(
    "declaration",
    [
        "vec2 size @gl_PointSize",
        "float size @gl_PointSize @location(2)",
        "float other @gl_PointSize; float size @gl_PointSize",
    ],
)
def test_point_size_is_a_single_float_output(tmp_path, declaration):
    source = VS.replace("float size @gl_PointSize", declaration)
    with pytest.raises(BuiltinValueUnsupportedError, match="PointSize"):
        translate(tmp_path, "invalid.cgl", source)


@pytest.mark.parametrize(
    "body",
    [
        "void main(out float size @gl_PointSize) { size = 1.; }",
        "float main() @gl_PointSize { return 1.; }",
    ],
)
def test_unsupported_point_size_forms_never_become_user_varyings(tmp_path, body):
    with pytest.raises(BuiltinValueUnsupportedError, match="PointSize"):
        translate(tmp_path, "invalid.cgl", "shader V { vertex { " + body + " } }")


def test_point_size_is_distinct_from_a_user_psize_semantic(tmp_path):
    from crosstl.translator import parse
    from crosstl.translator.codegen import get_codegen
    from crosstl.translator.semantics import apply_rule_carrying

    user = translate(tmp_path, "custom.cgl", VS.replace("@gl_PointSize", "@PSIZE"))
    assert "PSIZE" in user and "vk::builtin" not in user
    source = VS.replace("@gl_PointSize", "@builtin(point_size)")
    code = translate(tmp_path, "size.cgl", source)
    assert code.count('[[vk::builtin("PointSize")]]') == 1
    ast = parse(source)
    apply_rule_carrying(ast, "cgl", "directx")
    with pytest.raises(BuiltinValueUnsupportedError, match="before lowering"):
        get_codegen(PROFILE).generate_stage(ast, "vertex")


def translate(tmp_path, name, source, profile=PROFILE):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=profile, format_output=False)


def test_point_sprites_require_an_explicit_vulkan_target(tmp_path):
    code = translate(tmp_path, "sample.frag", FRAGMENT)
    assert code.startswith("#ifndef __spirv__\n#error")
    assert code.count("[[vk::ext_builtin_input(16)]]") == 1
    assert "static const float2 crossglPointCoord;" in code
    assert " : POINTCOORD" not in code
    assert not directx_target_profiles_for_source(code)
    assert dxc_validation_arguments_for_source(code) == (
        "-spirv",
        "-fspv-target-env=vulkan1.1",
    )
    windows = "\ufeff" + code.replace("\n", "\r\n")
    assert dxc_validation_arguments_for_source(
        windows
    ) == dxc_validation_arguments_for_source(code)
    assert "-spirv" not in dxc_compiler_arguments_for_source(code)
    assert not dxc_validation_arguments_for_source("/*\n" + code + "*/")
    for target in ("hlsl", "directx", "dx11", "dx12"):
        code = translate(tmp_path, "sample.frag", FRAGMENT, target)
        assert "ext_builtin_input" not in code and " : POINTCOORD" in code


def test_only_point_size_gets_the_vulkan_attribute(tmp_path):
    code = translate(tmp_path, "sample.vert", VERTEX)
    assert code.count('[[vk::builtin("PointSize")]]') == 1
    assert "gl_PointSize: PSIZE" in code
    ordinary = translate(tmp_path, "sample.vert", VERTEX, "hlsl")
    assert "vk::builtin" not in ordinary
    assert "PSIZE" in ordinary
    assert not dxc_validation_arguments_for_source(ordinary)
    custom = translate(
        tmp_path, "var.cgl", SINGLE.replace("@gl_PointCoord", "@POINTCOORD")
    )
    assert "POINTCOORD" in custom
    assert "ext_builtin_input" not in custom


def test_raw_ast_and_structured_point_input_keep_other_fields(tmp_path):
    from crosstl.translator import parse
    from crosstl.translator.codegen import get_codegen

    ast = parse(POINTS)
    code = get_codegen(PROFILE).generate_stage(ast, "fragment")
    assert code.count("[[vk::ext_builtin_input(16)]]") == 1
    assert "float weight: TEXCOORD1" in code
    assert re.search(r"pixel\.uv = pixel_uv\d+;", code)
    assert "pixel.weight = pixel_signature.weight;" in code
    assert PROFILE not in ast.annotations
    member = ast.structs[0].members[0]
    assert member.attributes[0].name == "builtin"
    assert member.attributes[0].arguments[0].name == "point_coord"
    assert get_codegen(PROFILE).generate_stage(ast, "fragment") == code
    plain = translate(tmp_path, "plain.cgl", POINTS, "directx")
    assert "ext_builtin_input" not in plain and "TriangleStream<" in plain


@pytest.mark.parametrize(
    "param",
    [
        "float pc @gl_PointCoord",
        "ivec2 pc @gl_PointCoord",
        "vec2 pc @gl_PointCoord @location(1)",
        "vec2 pc @gl_PointCoord, vec2 other @gl_PointCoord",
        "out vec2 pc @gl_PointCoord",
    ],
)
def test_invalid_points_are_refused(tmp_path, param):
    with pytest.raises(BuiltinValueUnsupportedError, match="PointCoord"):
        translate(
            tmp_path, "invalid.cgl", SINGLE.replace("vec2 pc @gl_PointCoord", param)
        )


def test_point_coord_is_fragment_only(tmp_path):
    with pytest.raises(BuiltinValueUnsupportedError, match="PointCoord"):
        translate(tmp_path, "invalid.cgl", SINGLE.replace("fragment", "vertex"))


@pytest.mark.parametrize(
    ("name", "source", "stage", "builtin"),
    [
        ("sprite.frag", FRAGMENT, "ps", "PointCoord"),
        ("sprite.vert", VERTEX, "vs", "PointSize"),
        ("varyings.cgl", VARYINGS, "vs", "PointSize"),
        ("stage.cgl", SPRITE, "ps", "PointCoord"),
        ("groups.comp", GROUPS, "cs", "NumWorkgroups"),
        ("input.cgl", POINTS, "ps", "PointCoord"),
        ("value.cgl", SINGLE, "ps", "PointCoord"),
    ],
)
def test_dxc_preserves_the_rasterizer_builtin(tmp_path, name, source, stage, builtin):
    if not all(shutil.which(tool) for tool in ("dxc", "spirv-dis", "spirv-val")):
        pytest.skip("DXC and SPIRV-Tools are required")
    code = translate(tmp_path, name, source)
    path = tmp_path / "sprite.hlsl"
    path.write_text(code, encoding="utf-8")
    binary = tmp_path / "sprite.spv"
    flags = [
        "-WX",
        "-T",
        stage + "_6_6",
        "-E",
        stage.upper() + "Main",
        "-Fo",
        str(binary),
        str(path),
    ]
    result = subprocess.run(
        ["dxc", *dxc_validation_arguments_for_source(code), *flags],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    subprocess.run(
        ["spirv-val", "--target-env", "vulkan1.1", str(binary)], check=True, timeout=60
    )
    module = subprocess.check_output(["spirv-dis", str(binary)], text=True, timeout=60)
    assert module.count("BuiltIn " + builtin) == 1
    if source == POINTS:
        assert "OpDecorate %in_var_TEXCOORD1 Location 1" in module
        assert module.count(" Location ") == 2
    if source == VARYINGS:
        # A name like TEXCOORD3 alone gets location 0 when its declaration
        # comes first. Check DXC's actual linkage.
        for index in (3, 0):
            assert f"OpDecorate %in_var_TEXCOORD{index} Location {index}" in module
    if source == GROUPS:
        assert module.count(" Binding ") == 1
    binary.unlink()
    result = subprocess.run(["dxc", *flags], text=True, capture_output=True, timeout=60)
    assert result.returncode != 0 and "requires DXC -spirv" in result.stderr
    assert not binary.exists()


@pytest.mark.parametrize("workers", [1, 2])
def test_project_keeps_profile_out_of_dxil_runtime(tmp_path, workers):
    from crosstl.project import (
        ProjectConfig,
        build_runtime_artifact_manifest,
        build_runtime_loader_manifest,
        build_runtime_package,
        translate_project,
        validate_project_report,
    )

    (tmp_path / "sprite.cgl").write_text(SINGLE, encoding="utf-8")
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=("*.cgl",),
        targets=(PROFILE, "opengl"),
        output_dir="out",
    )
    report = translate_project(config, format_output=False, max_workers=workers)
    path = tmp_path / "report.json"
    report.write_json(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["summary"]["translatedCount"] == 2, data["diagnostics"]
    artifacts = {a["target"]: a for a in data["artifacts"]}
    assert artifacts["directx"]["provenance"]["targetProfile"] == PROFILE
    assert "targetProfile" not in artifacts["opengl"]["provenance"]
    assert validate_project_report(path)["success"]
    manifest = build_runtime_artifact_manifest(path)
    assert manifest["success"], manifest["diagnostics"]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    package = tmp_path / "pack"
    build_runtime_package(manifest_path, package)
    loader = build_runtime_loader_manifest(package / "runtime-package.json")
    units = {a["target"]: a for a in loader["loadUnits"]}
    unit = units["directx"]
    assert not unit["validation"]["loadReady"]
    assert any(b["kind"] == "compile-vulkan-hlsl" for b in unit["blockers"])
    assert not any(
        b["kind"] == "compile-vulkan-hlsl" for b in units["opengl"]["blockers"]
    )
    plain = (tmp_path / artifacts["opengl"]["path"]).read_text(encoding="utf-8")
    assert "gl_PointCoord" in plain and "ext_builtin_input" not in plain
    assert unit["loadSteps"][0]["metadata"]["targetProfiles"] == []
    commands = unit["loadSteps"][-1]["metadata"]["commandInput"]["commands"]
    assert commands and all("-spirv" in command for command in commands)


def test_spirv_stage_interfaces_preserve_point_attributes(tmp_path):
    vertex = translate(tmp_path, "vertex.cgl", VARYINGS)
    assert '[[vk::builtin("PointSize")]]' in vertex
    assert "[[vk::location(3)]]" in vertex and "[[vk::location(0)]]" in vertex
    assert "ext_builtin_input(16)" in translate(tmp_path, "frag.cgl", SPRITE)
    assert 'vk::builtin("PointSize")' not in translate(
        tmp_path, "unused.cgl", VARYINGS.replace("size = color.x;", "")
    )
    with pytest.raises(BuiltinValueUnsupportedError):
        translate(
            tmp_path,
            "invalid.cgl",
            SPRITE.replace("uv @input", "uv @input @location(1)"),
        )


def test_compute_dispatch_counts_come_from_vulkan(tmp_path):
    code = translate(tmp_path, "groups.comp", GROUPS)
    assert "[[vk::ext_builtin_input(24)]] static const uint3" in code
    assert "CrossGLDispatchInfo" not in code
    ordinary = translate(tmp_path, "groups.comp", GROUPS, "directx")
    assert "cbuffer CrossGLDispatchInfo" in ordinary
    assert "ext_builtin_input" not in ordinary
