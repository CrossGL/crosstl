from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = ROOT / "demos" / "open-source-porting"
CASE_ROOT = DEMO_ROOT / "cases"
DEMO_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "demo.yml"


def _load_demo_runner():
    spec = importlib.util.spec_from_file_location(
        "open_source_demo", DEMO_ROOT / "run_demo.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _upstream_source_path(entry):
    source_prefix = f"{entry['repository']}/blob/{entry['commit']}/"
    if not entry["sourceUrl"].startswith(source_prefix):
        raise AssertionError(f"sourceUrl does not match repository/commit: {entry}")
    return entry["sourceUrl"][len(source_prefix) :]


def test_open_source_demo_third_party_notices_cover_manifest_sources():
    notices = (DEMO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    notice_blocks = [block for block in re.split(r"(?m)^## ", notices) if block.strip()]
    missing = []

    for case_dir in sorted(path for path in CASE_ROOT.iterdir() if path.is_dir()):
        manifest = json.loads((case_dir / "corpus.json").read_text(encoding="utf-8"))

        for entry in manifest["entries"]:
            source_path = _upstream_source_path(entry)
            covered = any(
                entry["repository"] in block
                and entry["commit"] in block
                and (source_path in block or entry["sourceUrl"] in block)
                for block in notice_blocks
            )
            if not covered:
                missing.append(f"{case_dir.name}:{entry['id']} missing {source_path}")

    assert (
        not missing
    ), "Missing third-party notice coverage for manifest sources:\n" + "\n".join(
        missing
    )


def test_open_source_demo_case_targets_use_toml_project_config(tmp_path):
    runner = _load_demo_runner()
    (tmp_path / "crosstl.toml").write_text(
        """
        [project]
        output_dir = "crosstl-out"
        targets = [
            "cgl", # checked source-form target
            "opengl",
            # keep this trailing entry on a separate line
            "vulkan",
        ]

        [project.sources]
        "shaders/*.hlsl" = "directx"
        """,
        encoding="utf-8",
    )

    assert runner._case_targets(tmp_path) == ["cgl", "opengl", "vulkan"]


def test_open_source_demo_cases_have_pinned_manifests_and_references():
    runner = _load_demo_runner()
    case_dirs = sorted(path for path in CASE_ROOT.iterdir() if path.is_dir())

    assert {path.name for path in case_dirs} == {
        "angle-simple-texture-2d",
        "apple-modern-rendering-mesh-viewdir",
        "arm-opengl-es-sdk-cube",
        "glslang-push-constant-vertex",
        "glslang-spec-constant-vertex",
        "directx-graphics-samples-hello-const-buffers",
        "directx-graphics-samples-hello-triangle",
        "directx-graphics-samples-hello-texture",
        "directx-shader-compiler-groupshared-splat",
        "directx-shader-compiler-neg1",
        "directx-sdk-samples-tutorial02",
        "diligent-samples-tutorial02-cube",
        "diligent-samples-vrs-cube",
        "glfw-opengl-triangle",
        "godot-betsy-alpha-stitch",
        "libgdx-batch-shader",
        "lonelydevil-vulkan-tutorial-triangle",
        "monogame-sprite-effect",
        "metal-performance-testing-matmul",
        "nvidia-cuda-samples-vector-add",
        "nvpro-vk-mini-samples-rectangle",
        "ogl-samples-flat-color",
        "opencl-sdk-reduce",
        "opencl-sdk-saxpy",
        "openframeworks-noise-shader",
        "rocm-examples-add-kernel",
        "rocm-examples-bit-extract",
        "raylib-base-fragment",
        "raylib-base-vertex",
        "raylib-lighting-shader-pair",
        "renderdoc-vktext-fragment",
        "rust-gpu-compute-collatz",
        "rust-gpu-graphics-stage-inputs",
        "rust-gpu-vulkan-examples-triangle-overlay",
        "sascha-willems-vulkan-conservative-triangle",
        "sascha-willems-vulkan-headless-compute",
        "slang-default-parameter-compute",
        "slang-hello-world-compute",
        "spirv-cross-round-fragment",
        "spirv-tools-basic-src",
        "vulkan-tools-cube",
        "vulkan-samples-dynamic-line-grid",
    }

    for case_dir in case_dirs:
        config_targets = set(runner._case_targets(case_dir))
        manifest = json.loads((case_dir / "corpus.json").read_text(encoding="utf-8"))

        assert manifest["schemaVersion"] == 1
        assert manifest["entries"], case_dir.name
        assert not (case_dir / "crosstl-out" / "portability-report.json").exists()

        for entry in manifest["entries"]:
            assert (case_dir / entry["path"]).is_file()
            assert entry["sourceUrl"].startswith(entry["repository"])
            assert re.fullmatch(r"[0-9a-f]{40}", entry["commit"])
            assert set(entry["targets"]).issubset(config_targets)

        assert {
            target for entry in manifest["entries"] for target in entry["targets"]
        } == config_targets

        output_targets = {
            target_dir.name
            for target_dir in (case_dir / "crosstl-out").iterdir()
            if target_dir.is_dir()
            and any(path.is_file() for path in target_dir.rglob("*"))
        }
        assert output_targets == config_targets

        for target in config_targets:
            target_dir = case_dir / "crosstl-out" / target
            assert target_dir.is_dir(), f"{case_dir.name} missing {target} references"
            assert any(path.is_file() for path in target_dir.rglob("*"))


def test_open_source_demo_workflow_runs_platform_toolchain_smokes():
    workflow = DEMO_WORKFLOW_PATH.read_text(encoding="utf-8")

    assert "os: [ubuntu-latest, macOS-latest, windows-latest]" in workflow
    assert "glslang-tools spirv-tools" in workflow
    assert "DirectXShaderCompiler/releases/download/v1.9.2602.24" in workflow
    assert "--run-toolchains" in workflow
    assert "--require-toolchain-runs" in workflow
    assert '--target "$target"' in workflow
    assert (
        'run_demo_smoke_checks opengl linux-opengl "Linux OpenGL smoke checks"'
        in workflow
    )
    assert (
        'run_demo_smoke_checks vulkan linux-vulkan "Linux Vulkan smoke checks"'
        in workflow
    )
    assert (
        'run_demo_smoke_checks metal macos-metal "macOS Metal smoke checks"' in workflow
    )
    assert (
        'run_demo_smoke_checks directx windows-directx "Windows DirectX smoke checks"'
        in workflow
    )
    assert "steps.opengl_smoke.outcome == 'failure'" in workflow
    assert "macOS Metal compile references" in workflow
    assert "Windows DirectX compile references" in workflow
    assert '--emit-case-args "$target"' in workflow
    assert "--emit-artifact-paths metal" in workflow
    assert "--compile-directx-references" in workflow
    assert '--compiler-output-dir "$out_dir"' in workflow
    assert "--emit-directx-compile-jobs" not in workflow
    assert "open-source-porting-demo-reports-${{ matrix.os }}" in workflow
    assert "write_demo_failure_summary" in workflow
    assert "--demo-step" in workflow
    assert "open-source-porting-demo-$profile" in workflow
    assert "open-source-porting-demo-macos-metal-compile" in workflow
    assert "open-source-porting-demo-windows-directx-compile" in workflow
    assert "build/reports/demo-reports/**/*-failure-summary.json" in workflow


def _workflow_step_block(workflow: str, step_name: str) -> str:
    marker = f"      - name: {step_name}"
    start = workflow.index(marker)
    next_step = workflow.find("\n      - name:", start + len(marker))
    return workflow[start:] if next_step == -1 else workflow[start:next_step]


@pytest.mark.parametrize(
    "step_name",
    ["Run open-source porting demo tests", "Verify checked-in demo artifacts"],
)
def test_demo_portable_checks_run_once_on_linux(step_name):
    workflow = DEMO_WORKFLOW_PATH.read_text(encoding="utf-8")
    block = _workflow_step_block(workflow, step_name)
    assert "if: runner.os == 'Linux'" in block
    assert "continue-on-error" not in block


def test_demo_portable_checks_keep_all_cases_and_bounded_workers():
    workflow = DEMO_WORKFLOW_PATH.read_text(encoding="utf-8")
    tests = _workflow_step_block(workflow, "Run open-source porting demo tests")
    artifacts = _workflow_step_block(workflow, "Verify checked-in demo artifacts")
    assert 'PYTEST_XDIST_AUTO_NUM_WORKERS: "2"' in workflow
    assert 'pip install -e ".[test]"' in _workflow_step_block(
        workflow, "Install CrossTL"
    )
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    test_extra = pyproject["project"]["optional-dependencies"]["test"]
    assert "pytest-xdist" in test_extra
    assert "python -m pytest -q -n auto" in tests
    push = workflow.split("  push:", 1)[1].split("  pull_request:", 1)[0]
    pr = workflow.split("  pull_request:", 1)[1].split("  workflow_dispatch:", 1)[0]
    for path in (
        "crosstl/**",
        "pyproject.toml",
        "demos/open-source-porting/**",
        ".github/workflows/demo.yml",
    ):
        assert f'- "{path}"' in push
        assert f'- "{path}"' in pr
    assert "find demos/open-source-porting/cases" in artifacts
    assert "--target" not in artifacts
    assert "brew install" not in workflow


def _cases_for_target(runner, target: str) -> set[str]:
    return {
        case_dir.name
        for case_dir in CASE_ROOT.iterdir()
        if case_dir.is_dir() and target in runner._case_targets(case_dir)
    }


def _assert_workflow_step_uses_case_generator(
    workflow: str, step_name: str, target: str
) -> None:
    block = _workflow_step_block(workflow, step_name)
    assert f"run_demo_smoke_checks {target} " in block
    helper = _workflow_step_block(workflow, "Prepare demo failure summary helper")
    assert '--emit-case-args "$target"' in helper
    assert '--case="$case_name"' in helper
    assert "write_demo_failure_summary " in helper
    assert "--case " not in block


def test_open_source_demo_runner_case_arg_generation_matches_checked_targets():
    runner = _load_demo_runner()

    for target in ("opengl", "vulkan", "metal", "directx"):
        args = runner._case_args_for_target(target)
        assert args[::2] == ["--case"] * (len(args) // 2)
        assert set(args[1::2]) == _cases_for_target(runner, target)


def test_open_source_demo_workflow_uses_generated_case_smoke_lists():
    workflow = DEMO_WORKFLOW_PATH.read_text(encoding="utf-8")

    _assert_workflow_step_uses_case_generator(
        workflow, "Linux OpenGL smoke checks", "opengl"
    )
    _assert_workflow_step_uses_case_generator(
        workflow, "Linux Vulkan smoke checks", "vulkan"
    )
    _assert_workflow_step_uses_case_generator(
        workflow, "macOS Metal smoke checks", "metal"
    )
    _assert_workflow_step_uses_case_generator(
        workflow, "Windows DirectX smoke checks", "directx"
    )


def test_open_source_demo_workflow_compile_reference_paths_exist():
    runner = _load_demo_runner()
    workflow = DEMO_WORKFLOW_PATH.read_text(encoding="utf-8")

    metal_block = _workflow_step_block(workflow, "macOS Metal compile references")
    assert "--emit-artifact-paths metal" in metal_block
    assert "--artifact-suffix .metal" in metal_block
    metal_paths = set(runner._artifact_paths_for_target("metal", ".metal"))
    assert {
        str(path.relative_to(ROOT))
        for path in CASE_ROOT.glob("*/crosstl-out/metal/*.metal")
    } == metal_paths
    assert all((ROOT / path).is_file() for path in metal_paths)

    directx_block = _workflow_step_block(workflow, "Windows DirectX compile references")
    assert "--compile-directx-references" in directx_block
    assert '--compiler-output-dir "$out_dir"' in directx_block
    assert 'if ! "${command[@]}"; then' in directx_block
    assert "write_demo_failure_summary \\" in directx_block
    assert "exit 1" in directx_block
    assert "--emit-directx-compile-jobs" not in directx_block
    assert "while read -r shader entry profile" not in directx_block
    directx_jobs = runner._directx_compile_jobs()
    directx_paths = {path for path, _entry, _profile in directx_jobs}
    assert {
        str(path.relative_to(ROOT))
        for path in CASE_ROOT.glob("*/crosstl-out/directx/*.hlsl")
    } == directx_paths
    assert all((ROOT / path).is_file() for path in directx_paths)
    assert (
        "demos/open-source-porting/cases/diligent-samples-vrs-cube/"
        "crosstl-out/directx/CubeFDM_fs.hlsl",
        "PSMain",
        "ps_6_4",
    ) in directx_jobs
    sprite_path = (
        "demos/open-source-porting/cases/monogame-sprite-effect/"
        "crosstl-out/directx/SpriteEffect.hlsl"
    )
    assert (sprite_path, "VSMain", "vs_6_0") in directx_jobs
    assert (sprite_path, "PSMain", "ps_6_0") in directx_jobs
    mesh_path = (
        "demos/open-source-porting/cases/apple-modern-rendering-mesh-viewdir/"
        "crosstl-out/directx/AAPLMeshRenderer.hlsl"
    )
    assert (mesh_path, "VSMain", "vs_6_2") in directx_jobs


def test_open_source_demo_directx_compile_command_uses_source_requirements(tmp_path):
    runner = _load_demo_runner()
    mesh_path = (
        "demos/open-source-porting/cases/apple-modern-rendering-mesh-viewdir/"
        "crosstl-out/directx/AAPLMeshRenderer.hlsl"
    )

    command = runner._directx_compile_command(
        mesh_path,
        "VSMain",
        "vs_6_0",
        output_dir=tmp_path,
    )

    assert command[:4] == ["dxc", "-T", "vs_6_2", "-enable-16bit-types"]
    assert command[4:7] == ["-E", "VSMain", mesh_path]
    assert command[7] == "-Fo"
    assert command[8] == str(
        tmp_path
        / "demos_open-source-porting_cases_apple-modern-rendering-mesh-viewdir_"
        "crosstl-out_directx_AAPLMeshRenderer_hlsl_VSMain_vs_6_2.dxil"
    )


def test_open_source_demo_directx_compile_references_require_dxc(tmp_path, monkeypatch):
    runner = _load_demo_runner()
    monkeypatch.setattr(runner.shutil, "which", lambda executable: None)

    with pytest.raises(SystemExit, match="dxc is required"):
        runner._compile_directx_references(tmp_path)


def test_open_source_demo_artifact_comparison_normalizes_platform_text(tmp_path):
    runner = _load_demo_runner()
    lf_text = tmp_path / "shader.glsl"
    crlf_text = tmp_path / "shader-windows.glsl"
    lf_source_map = tmp_path / "shader.source-remap.json"
    windows_source_map = tmp_path / "shader-windows.source-remap.json"

    lf_text.write_bytes(b"void main() {\n}\n")
    crlf_text.write_bytes(b"void main() {\r\n}\r\n\r\n")
    lf_source_map.write_text(
        json.dumps(
            {
                "generatedFile": "crosstl-out/cgl/shader.cgl",
                "mappings": [{"generated": {"line": 1, "offset": 0}}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    windows_source_map.write_text(
        json.dumps(
            {
                "generatedFile": r"crosstl-out\cgl\shader.cgl",
                "mappings": [{"generated": {"line": 1, "offset": 0}}],
            }
        )
        + "\r\n",
        encoding="utf-8",
    )

    assert runner._comparison_bytes(lf_text) == runner._comparison_bytes(crlf_text)
    assert runner._comparison_bytes(lf_source_map) == runner._comparison_bytes(
        windows_source_map
    )


def test_open_source_demo_runner_requires_toolchain_runs_per_selected_target(tmp_path):
    runner = _load_demo_runner()
    original_run = runner.subprocess.run

    class Completed:
        returncode = 0
        stdout = json.dumps(
            {
                "success": True,
                "diagnosticCounts": {},
                "toolchainRunStatusCounts": {"ok": 1, "failed": 0},
                "toolchainRunStatusByTarget": {
                    "opengl": {"okCount": 1, "failedCount": 0, "runCount": 1}
                },
            }
        )
        stderr = ""

    def fake_run(*args, **kwargs):
        return Completed()

    runner.subprocess.run = fake_run
    try:
        try:
            runner._validate_report(
                tmp_path / "report.json",
                run_toolchains=True,
                require_toolchain_runs=True,
                selected_targets=["opengl", "vulkan"],
                reports_dir=None,
                case_name="example",
            )
        except SystemExit as exc:
            assert "vulkan: ok=0, failed=0" in str(exc)
        else:
            raise AssertionError("Expected missing target toolchain run to fail")
    finally:
        runner.subprocess.run = original_run


@pytest.mark.parametrize(
    "case,target",
    [
        ("directx-graphics-samples-hello-triangle", "cgl"),
        ("directx-shader-compiler-neg1", "directx"),
        ("openframeworks-noise-shader", "directx"),
        ("raylib-lighting-shader-pair", "directx"),
        ("raylib-lighting-shader-pair", "metal"),
        ("vulkan-samples-dynamic-line-grid", "directx"),
        ("apple-modern-rendering-mesh-viewdir", "directx"),
        ("apple-modern-rendering-mesh-viewdir", "opengl"),
    ],
)
def test_open_source_demo_runner_verifies_fast_reference_subset(case, target):
    result = subprocess.run(
        [
            sys.executable,
            "demos/open-source-porting/run_demo.py",
            "--check",
            "--case",
            case,
            "--target",
            target,
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"{case}: verified {target}" in result.stdout


def test_raylib_lighting_reference_preserves_source_grouping_and_spans():
    case = CASE_ROOT / "raylib-lighting-shader-pair"
    original = (case / "lighting.fs").read_text(encoding="utf-8")
    generated = (case / "crosstl-out/metal/lighting.fs.metal").read_text(
        encoding="utf-8"
    )
    assert (
        "finalColor = (texelColor*((tint + vec4(specular, 1.0))*vec4(lightDot, 1.0)));"
        in original
    )
    assert (
        "finalColor = texelColor * ((tint + float4(specular, 1.0)) * float4(lightDot, 1.0));"
        in generated
    )
    remap = json.loads(
        (case / "crosstl-out/metal/lighting.fs.source-remap.json").read_text(
            encoding="utf-8"
        )
    )
    assert remap["mappings"]
    for mapping in remap["mappings"]:
        for key, text in (("original", original), ("generated", generated)):
            span = mapping[key]
            lines = text.splitlines(keepends=True)
            start = sum(len(line) for line in lines[: span["line"] - 1])
            end = sum(len(line) for line in lines[: span["endLine"] - 1])
            assert span["column"] == span["endColumn"] == 1
            assert span["offset"] == start
            assert span["endOffset"] == end
            assert span["length"] == end - start


@pytest.mark.parametrize("targets", [["directx"], []])
def test_open_source_demo_update_preserves_unselected_targets(tmp_path, targets):
    runner = _load_demo_runner()
    original = CASE_ROOT / "directx-shader-compiler-neg1"
    case_dir = tmp_path / original.name
    shutil.copytree(original, case_dir)
    output = case_dir / runner.OUTPUT_DIR_NAME
    selected = targets or runner._case_targets(case_dir)
    for target in runner._case_targets(case_dir):
        (output / target / "stale.txt").write_bytes(b"previous output\n")
    before = {
        path.relative_to(output): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }

    runner._run_case(
        case_dir,
        targets=targets,
        update=True,
        run_toolchains=False,
        require_toolchain_runs=False,
        reports_dir=None,
    )

    runner._compare_artifacts(original, case_dir, selected)
    after = {
        path.relative_to(output): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }
    assert not (output / runner.REPORT_NAME).exists()
    assert {
        path: data for path, data in after.items() if path.parts[0] not in selected
    } == {path: data for path, data in before.items() if path.parts[0] not in selected}


@pytest.mark.parametrize(
    "failure", ["translation", "validation", "missing-artifacts", "empty-artifacts"]
)
def test_open_source_demo_failed_update_preserves_references(
    tmp_path, monkeypatch, failure
):
    runner = _load_demo_runner()
    original = CASE_ROOT / "directx-shader-compiler-neg1"
    case_dir = tmp_path / original.name
    shutil.copytree(original, case_dir)
    before = {
        path.relative_to(case_dir): path.read_bytes()
        for path in case_dir.rglob("*")
        if path.is_file()
    }

    def translate(*, work_dir, targets):
        assert work_dir != case_dir
        output = work_dir / runner.OUTPUT_DIR_NAME
        output.mkdir()
        artifact = output / "directx" / "neg1.hlsl"
        artifact.parent.mkdir()
        artifact.write_text("unvalidated output\n", encoding="utf-8")
        if failure == "empty-artifacts":
            (output / "opengl" / "empty").mkdir(parents=True)
        if failure == "translation":
            raise SystemExit("translation failed")
        return output / runner.REPORT_NAME

    def validate(*args, **kwargs):
        if failure == "validation":
            raise SystemExit("validation failed")

    monkeypatch.setattr(runner, "_translate_case", translate)
    monkeypatch.setattr(runner, "_validate_report", validate)
    with pytest.raises(SystemExit, match="failed|no artifacts for opengl"):
        runner._run_case(
            case_dir,
            targets=["directx", "opengl"],
            update=True,
            run_toolchains=False,
            require_toolchain_runs=False,
            reports_dir=None,
        )
    after = {
        path.relative_to(case_dir): path.read_bytes()
        for path in case_dir.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_open_source_demo_runner_ignores_trailing_text_artifact_whitespace(tmp_path):
    runner = _load_demo_runner()
    expected = tmp_path / "expected.spvasm"
    actual = tmp_path / "actual.spvasm"
    expected.write_text("OpFunctionCall %8 %20\nOpReturn\n", encoding="utf-8")
    actual.write_text("OpFunctionCall %8 %20 \r\nOpReturn\t\r\n", encoding="utf-8")

    assert runner._comparison_bytes(expected) == runner._comparison_bytes(actual)


@pytest.mark.parametrize("line_preserving", [False, True])
def test_demo_reference_normalization_rebuilds_generated_byte_spans(
    tmp_path, line_preserving
):
    runner = _load_demo_runner()
    source = tmp_path / "source.cgl"
    generated = tmp_path / "crosstl-out/cgl/source.cgl"
    generated.parent.mkdir(parents=True)
    source.write_bytes(b"// \xc3\xa9\nvoid source() {}\n")
    content = (
        source.read_bytes() if line_preserving else b"// translated\nvoid target() {}\n"
    )
    generated.write_bytes(content.replace(b"\n", b"\r\n") + b"\r\n \t")
    original_span = runner._file_span(source, "source.cgl").to_json()
    sidecar = generated.with_name("source.source-remap.json")
    runner._write_source_remap_sidecar(
        sidecar,
        {
            "schemaVersion": 1,
            "generatedFile": "crosstl-out/cgl/source.cgl",
            "mappings": [
                {
                    "original": original_span,
                    "generated": (
                        runner._file_span(
                            generated, "crosstl-out/cgl/source.cgl"
                        ).to_json()
                    ),
                }
            ],
        },
    )

    runner._normalize_artifacts(tmp_path / "crosstl-out", ["cgl"])

    assert generated.read_bytes() == content
    mappings = json.loads(sidecar.read_text())["mappings"]
    assert len(mappings) == (2 if line_preserving else 1)
    assert mappings[-1]["generated"]["endOffset"] == len(content)
    assert mappings[-1]["generated"]["endLine"] == 3
    assert mappings[-1]["generated"]["endColumn"] == 1
    assert mappings[-1]["original"]["endOffset"] == len(source.read_bytes())
    for mapping in mappings:
        span = mapping["generated"]
        assert span["length"] == span["endOffset"] - span["offset"]
    unchanged = sidecar.read_bytes()
    runner._normalize_artifacts(tmp_path / "crosstl-out", ["cgl"])
    assert sidecar.read_bytes() == unchanged


def test_open_source_demo_artifact_comparison_detects_source_map_offset_drift(
    tmp_path,
):
    runner = _load_demo_runner()
    baseline = tmp_path / "baseline.source-remap.json"
    drifted = tmp_path / "drifted.source-remap.json"
    baseline.write_text(
        json.dumps(
            {
                "generatedFile": "crosstl-out/cgl/shader.cgl",
                "mappings": [
                    {
                        "generated": {
                            "line": 1,
                            "offset": 0,
                            "endOffset": 24,
                            "length": 24,
                        }
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    drifted.write_text(
        json.dumps(
            {
                "generatedFile": "crosstl-out/cgl/shader.cgl",
                "mappings": [
                    {
                        "generated": {
                            "line": 1,
                            "offset": 5,
                            "endOffset": 29,
                            "length": 24,
                        }
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert runner._comparison_bytes(baseline) != runner._comparison_bytes(drifted)


def test_open_source_demo_compare_artifacts_fails_on_source_map_offset_drift(
    tmp_path,
):
    runner = _load_demo_runner()
    case_dir = tmp_path / "case"
    work_dir = tmp_path / "work"
    for root, offset in ((case_dir, 0), (work_dir, 7)):
        target_dir = root / runner.OUTPUT_DIR_NAME / "cgl"
        target_dir.mkdir(parents=True)
        (target_dir / "shader.source-remap.json").write_text(
            json.dumps(
                {
                    "generatedFile": "crosstl-out/cgl/shader.cgl",
                    "mappings": [
                        {
                            "generated": {
                                "line": 1,
                                "offset": offset,
                                "endOffset": offset + 10,
                                "length": 10,
                            }
                        }
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )

    try:
        runner._compare_artifacts(case_dir, work_dir, ["cgl"])
    except SystemExit as exc:
        assert "shader.source-remap.json" in str(exc)
        assert "run_demo.py --update --case case`" in str(exc)
    else:
        raise AssertionError("Expected source-map offset drift to fail verification")


def test_open_source_demo_corpus_entries_classify_translation_units():
    runner = _load_demo_runner()
    support_files = set()
    for case_dir in sorted(
        path for path in CASE_ROOT.iterdir() if (path / "crosstl.toml").is_file()
    ):
        assert runner._corpus_manifest_problems(case_dir) == [], case_dir.name
        translation_units = runner._translation_unit_paths(case_dir)
        manifest = json.loads((case_dir / "corpus.json").read_text(encoding="utf-8"))
        for entry in manifest["entries"]:
            role = entry.get("role", "translation_unit")
            assert role in {"translation_unit", "support_file"}, case_dir.name
            translated = entry["path"].replace("\\", "/") in translation_units
            if role == "translation_unit":
                assert translated, f"{case_dir.name}:{entry['path']}"
            else:
                assert not translated, f"{case_dir.name}:{entry['path']}"
                support_files.add(f"{case_dir.name}:{entry['path']}")

    assert support_files == {
        "metal-performance-testing-matmul:ShaderParams.h",
        "monogame-sprite-effect:Macros.fxh",
    }


def test_open_source_demo_corpus_manifest_validation_flags_role_mismatch(tmp_path):
    runner = _load_demo_runner()
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "crosstl.toml").write_text(
        '[project]\ninclude = ["shader.glsl"]\n'
        'targets = ["cgl"]\noutput_dir = "crosstl-out"\n',
        encoding="utf-8",
    )
    (case_dir / "corpus.json").write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "entries": [
                    {"id": "a", "path": "missing.glsl"},
                    {"id": "b", "role": "support_file", "path": "shader.glsl"},
                ],
            }
        ),
        encoding="utf-8",
    )

    problems = runner._corpus_manifest_problems(case_dir)
    assert any("missing.glsl" in p and "translation_unit" in p for p in problems)
    assert any("shader.glsl" in p and "support_file" in p for p in problems)
    try:
        runner._validate_corpus_manifest(case_dir)
    except SystemExit as exc:
        assert "invalid corpus.json" in str(exc)
    else:
        raise AssertionError("Expected invalid corpus manifest to fail")


def test_open_source_demo_corpus_records_source_adjustments():
    runner = _load_demo_runner()
    adjusted = {}
    for case_dir in sorted(
        path for path in CASE_ROOT.iterdir() if (path / "crosstl.toml").is_file()
    ):
        manifest = json.loads((case_dir / "corpus.json").read_text(encoding="utf-8"))
        if "adjustments" not in manifest and "outOfScope" not in manifest:
            continue
        assert runner._corpus_manifest_problems(case_dir) == [], case_dir.name
        adjustments = manifest.get("adjustments", [])
        assert adjustments, case_dir.name
        for adjustment in adjustments:
            assert adjustment["kind"].strip()
            assert adjustment["summary"].strip()
        adjusted[case_dir.name] = {a["kind"] for a in adjustments}

    assert "godot-betsy-alpha-stitch" in adjusted
    assert "rocm-examples-add-kernel" in adjusted
    assert "rocm-examples-bit-extract" in adjusted
    assert "define-selection" in adjusted["rocm-examples-bit-extract"]


def test_open_source_demo_corpus_manifest_validation_flags_bad_adjustments(tmp_path):
    runner = _load_demo_runner()
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "crosstl.toml").write_text(
        '[project]\ninclude = ["shader.glsl"]\n'
        'targets = ["cgl"]\noutput_dir = "crosstl-out"\n',
        encoding="utf-8",
    )
    (case_dir / "corpus.json").write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "adjustments": [{"kind": "", "summary": "  "}],
                "outOfScope": [""],
                "entries": [{"id": "a", "path": "shader.glsl"}],
            }
        ),
        encoding="utf-8",
    )

    problems = runner._corpus_manifest_problems(case_dir)
    assert any("adjustments[0] kind" in p for p in problems)
    assert any("adjustments[0] summary" in p for p in problems)
    assert any("outOfScope" in p for p in problems)


def test_open_source_demo_runner_requires_toolchain_runs_per_artifact(tmp_path):
    runner = _load_demo_runner()
    original_run = runner.subprocess.run

    class Completed:
        returncode = 0
        stdout = json.dumps(
            {
                "success": True,
                "diagnosticCounts": {},
                "toolchainRunStatusCounts": {"ok": 1, "failed": 0},
                "toolchainRunStatusByTarget": {
                    "opengl": {"runCount": 2, "okCount": 1, "failedCount": 0}
                },
                "validation": {
                    "toolchainRuns": [
                        {
                            "target": "opengl",
                            "path": "crosstl-out/opengl/a.glsl",
                            "checkKind": "artifact",
                            "status": "ok",
                        },
                        {
                            "target": "opengl",
                            "path": "crosstl-out/opengl/b.glsl",
                            "checkKind": "artifact",
                            "status": "skipped",
                        },
                    ]
                },
            }
        )
        stderr = ""

    def fake_run(*args, **kwargs):
        return Completed()

    runner.subprocess.run = fake_run
    try:
        try:
            runner._validate_report(
                tmp_path / "report.json",
                run_toolchains=True,
                require_toolchain_runs=True,
                selected_targets=["opengl"],
                reports_dir=None,
                case_name="example",
            )
        except SystemExit as exc:
            assert "crosstl-out/opengl/b.glsl" in str(exc)
            assert "crosstl-out/opengl/a.glsl" not in str(exc)
        else:
            raise AssertionError(
                "Expected an unvalidated translated artifact to fail the gate"
            )
    finally:
        runner.subprocess.run = original_run


def test_native_demo_requires_evidence_for_artifacts_missing_from_the_runs(
    tmp_path, monkeypatch
):
    runner = _load_demo_runner()
    paths = [f"crosstl-out/opengl/{name}.glsl" for name in ("first", "second")]
    (tmp_path / paths[0]).parent.mkdir(parents=True)
    (tmp_path / paths[0]).write_text("#version 460\nvoid main() {}\n")
    payload = {
        "success": True,
        "toolchainRunStatusCounts": {"ok": 1},
        "toolchainRunStatusByTarget": {"opengl": {"okCount": 1}},
        "validation": {
            "artifacts": [
                {
                    "status": "ok",
                    "target": "opengl",
                    "path": name,
                    "source": "first.vert",
                    "sourceBackend": "opengl",
                }
                for name in paths
            ],
            "toolchainRuns": [
                {
                    "target": "opengl",
                    "path": paths[0],
                    "status": "ok",
                    "command": ["glslangValidator", "--stdin", "-S", "vert"],
                    "checkKind": "artifact",
                    "returncode": 0,
                }
            ],
        },
    }

    def run(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, json.dumps(payload), "")

    monkeypatch.setattr(runner.subprocess, "run", run)
    with pytest.raises(SystemExit) as error:
        runner._validate_report(
            tmp_path / "crosstl-out/report.json",
            run_toolchains=True,
            require_toolchain_runs=True,
            selected_targets=["opengl"],
            reports_dir=tmp_path,
            case_name="sample",
        )
    assert paths[1] in str(error.value) and paths[0] not in str(error.value)
    checks = json.loads((tmp_path / "sample-native.json").read_text())
    assert [c["outcome"] for c in checks] == ["checked", "missing"]


@pytest.mark.parametrize(
    "target,filename,missing",
    [("opengl", "shaders.glsl", "-S frag"), ("directx", "shaders.hlsl", "-E PSMain")],
)
def test_missing_stage_cannot_hide_behind_another_entry(target, filename, missing):
    runner = _load_demo_runner()
    project = CASE_ROOT / "directx-graphics-samples-hello-triangle"
    path = f"crosstl-out/{target}/{filename}"
    artifact = {"target": target, "path": path, "status": "ok"}
    commands = runner._toolchain_smoke_commands(
        target, runner.TOOLCHAIN_BY_BACKEND[target], project / path, artifact=artifact
    )
    runs = [
        {**artifact, "command": command, "checkKind": kind, "returncode": 0}
        for command, kind in commands
    ]
    assert len(runs) == 2
    validation = {"artifacts": [artifact], "toolchainRuns": runs}
    payload = {"validation": validation}
    (complete,) = runner._artifact_checks(payload, [target], project=project)
    assert complete["outcome"] == "checked"
    surviving = next(r for r in runs if missing not in " ".join(r["command"]))
    validation["toolchainRuns"] = [surviving, surviving]
    (partial,) = runner._artifact_checks(payload, [target], project=project)
    assert partial["outcome"] == "missing" and missing in partial["detail"]


def test_spirv_assembly_is_not_a_validation_and_a_rejection_survives_the_failed_gate(
    tmp_path, monkeypatch
):
    runner = _load_demo_runner()
    path = "crosstl-out/vulkan/shader.spvasm"
    artifact = {"status": "ok", "target": "vulkan", "path": path}
    assembly = {
        **artifact,
        "checkKind": "artifact",
        "command": ["spirv-as"],
        "returncode": 0,
    }
    payload = {
        "success": False,
        "validation": {"artifacts": [artifact], "toolchainRuns": [assembly]},
    }
    (missing,) = runner._artifact_checks(payload, ["vulkan"])
    assert missing["outcome"] == "missing" and "spirv-val" in missing["detail"]
    rejected = {
        **assembly,
        "command": ["spirv-val"],
        "status": "failed",
        "returncode": 1,
        "stderr": "storage type rejected",
    }
    payload["validation"]["toolchainRuns"].append(rejected)

    def run(*args, **kwargs):
        return subprocess.CompletedProcess(args, 1, json.dumps(payload), "")

    monkeypatch.setattr(runner.subprocess, "run", run)
    with pytest.raises(SystemExit) as error:
        runner._validate_report(
            tmp_path / "report.json",
            run_toolchains=True,
            require_toolchain_runs=True,
            selected_targets=["vulkan"],
            reports_dir=tmp_path,
            case_name="sample",
        )
    assert error.value.code == 1
    (result,) = json.loads((tmp_path / "sample-native.json").read_text())
    assert (
        result["outcome"] == "rejected" and result["detail"] == "storage type rejected"
    )


def test_demo_metal_availability_requires_separate_reference_compilation():
    runner = _load_demo_runner()
    record = {
        "status": "ok",
        "target": "metal",
        "path": "crosstl-out/metal/a.metal",
        "checkKind": "tool-availability",
        "returncode": 0,
    }
    (check,) = runner._artifact_checks(
        {"validation": {"toolchainRuns": [record]}}, ["metal"]
    )
    assert check["outcome"] == "available"
    workflow = DEMO_WORKFLOW_PATH.read_text()
    metal = _workflow_step_block(workflow, "macOS Metal compile references")
    assert (
        "metal-references.tsv" in metal
        and "rejected\\t%s" in metal
        and "checked\\t%s" in metal
    )
    assert (
        "HEAD:crosstl HEAD:demos/open-source-porting HEAD:.github/workflows/demo.yml HEAD:pyproject.toml"
        in workflow
    )


def test_native_demo_stale_or_invalid_outputs_cannot_confirm_a_compilation():
    runner = _load_demo_runner()
    source = {"target": "directx", "path": "crosstl-out/directx/app.hlsl"}
    run = {**source, "checkKind": "artifact", "status": "ok", "returncode": 0}
    for artifact in (
        {**source, "status": "failed"},
        {**source, "status": "ok", "exists": False},
    ):
        results = {"validation": {"artifacts": [artifact], "toolchainRuns": [run]}}
        assert runner._artifact_checks(results, ["directx"]) == []
    for code in (None, False, 1):
        results = {
            "validation": {
                "artifacts": [{**source, "status": "ok"}],
                "toolchainRuns": [{**run, "returncode": code}],
            }
        }
        (check,) = runner._artifact_checks(results, ["directx"])
        assert check["outcome"] == "missing"


@pytest.mark.parametrize(
    "failure, expected",
    [
        ("translate", "Translation: exit 1"),
        ("validate", "Report validation: invalid report"),
        ("syntax", "CrossGL parsing: Cannot parse generated cgl/"),
        ("empty", "CrossGL parsing: The project generated no CrossGL shaders"),
        ("changed", "Output comparison:"),
        ("passed", ""),
    ],
)
def test_full_project_requires_reparsed_crossgl_and_all_outputs(
    tmp_path, monkeypatch, failure, expected
):
    runner = _load_demo_runner()
    case = CASE_ROOT / "directx-shader-compiler-neg1"
    reports = tmp_path / "ubuntu-latest/artifacts"

    def translate(*, work_dir, targets):
        if failure == "translate":
            raise SystemExit(1)
        output = work_dir / runner.OUTPUT_DIR_NAME
        shutil.copytree(case / runner.OUTPUT_DIR_NAME, output)
        shader = next((output / "cgl").glob("*.cgl"))
        if failure == "syntax":
            shader.write_text("shader main {", encoding="utf-8")
        if failure == "empty":
            shader.unlink()
        if failure == "changed":
            shader.write_text("shader changed {}", encoding="utf-8")
        return output / runner.REPORT_NAME

    def validate(*args, **kwargs):
        if failure == "validate":
            raise SystemExit("invalid report")

    monkeypatch.setattr(runner, "_translate_case", translate)
    monkeypatch.setattr(runner, "_validate_report", validate)

    def check(targets):
        runner._run_case(
            case,
            targets=targets,
            update=False,
            run_toolchains=False,
            require_toolchain_runs=False,
            reports_dir=reports,
        )

    result = reports / f"{case.name}-native.json"
    if expected:
        with pytest.raises(SystemExit):
            check([])
    else:
        check(["cgl"])
        assert not result.exists()
        check([])
    (entry,) = json.loads(result.read_text(encoding="utf-8"))
    assert entry["target"] == "project" and entry["path"] == "crosstl.toml"
    assert entry["outcome"] == ("rejected" if expected else "checked")
    assert entry["detail"].startswith(expected)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux workflow step")
def test_demo_workflow_records_remaining_projects_and_preserves_failure(tmp_path):
    import textwrap

    workflow = DEMO_WORKFLOW_PATH.read_text(encoding="utf-8")
    block = _workflow_step_block(workflow, "Verify checked-in demo artifacts")
    script = textwrap.dedent(block.split("run: |", 1)[1].split("shell: bash", 1)[0])
    script = script.replace("${{ matrix.os }}", "ubuntu-latest")
    helper = tmp_path / "build/reports/demo-failure-summary.sh"
    helper.parent.mkdir(parents=True)
    helper.write_text(
        'command_text() { echo "$*"; }\n'
        'write_demo_failure_summary() { echo "$3" >> failures; }\n'
        'python() { echo "$3" >> attempts; [[ "$3" != "--case=blocked" ]]; }\n'
    )
    for name in ("blocked", "working"):
        config = tmp_path / "demos/open-source-porting/cases" / name / "crosstl.toml"
        config.parent.mkdir(parents=True)
        config.touch()
    result = subprocess.run(["bash", "-c", script], cwd=tmp_path, check=False)
    assert result.returncode == 1
    assert (tmp_path / "failures").read_text().splitlines() == ["blocked"]
    assert (tmp_path / "attempts").read_text().splitlines() == [
        "--case=blocked",
        "--case=working",
    ]


@pytest.mark.skipif(
    sys.platform != "linux", reason="Exercise the workflow's Bash loops"
)
@pytest.mark.parametrize(
    "step",
    [
        "Linux OpenGL smoke checks",
        "Linux Vulkan smoke checks",
        "macOS Metal smoke checks",
        "Windows DirectX smoke checks",
        "macOS Metal compile references",
    ],
)
@pytest.mark.parametrize(
    "mode", ["empty", "failed", "partial", "mixed", "rejected", "clean"]
)
def test_native_demo_loops_require_valid_inventory_and_check_every_case(
    tmp_path, step, mode
):
    workflow = yaml.safe_load(DEMO_WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = {
        row["name"]: row.get("run", "")
        for row in workflow["jobs"]["open-source-porting"]["steps"]
    }
    preparation = steps["Prepare demo failure summary helper"]
    helper = tmp_path / "build/reports/demo-failure-summary.sh"
    helper.parent.mkdir(parents=True)
    helper.write_text(preparation.split("<<'BASH'\n", 1)[1].split("\nBASH", 1)[0] + r"""
        python() {
          if [[ "$1" == tools/pytest_failure_summary.py ]]; then
            echo "$*" >> summaries
            return 0
          fi
          if [[ "$2" == --emit-* ]]; then
            case "$MODE" in
              failed) return 9 ;;
              empty) return 0 ;;
            esac
            if [[ "$2" == --emit-case-args ]]; then
              echo '--case first --case second'
            else
              printf '%s\n' demos/open-source-porting/cases/{first,second}/crosstl-out/metal/x.metal
            fi
            if [[ "$MODE" == partial ]]; then return 7; fi
            return 0
          fi
          echo "$*" >> attempts
          if [[ "$MODE" == rejected ]]; then return 1; fi
          [[ "$MODE" != mixed || "$*" != *--case=first* ]]
        }
        xcrun() {
          echo "$*" >> attempts
          if [[ "$MODE" == rejected ]]; then return 1; fi
          [[ "$MODE" != mixed || "$*" != */first/* ]]
        }
        """)
    result = subprocess.run(
        ["bash", "-c", steps[step]],
        cwd=tmp_path,
        env={
            "RUNNER_TEMP": str(tmp_path),
            "DEMO_FAILURE_SUMMARY_DIR": str(tmp_path),
            "MODE": mode,
            "PATH": os.defpath,
        },
        check=False,
    )
    assert (result.returncode == 0) == (mode == "clean")
    attempts = tmp_path / "attempts"
    if mode in {"empty", "failed", "partial"}:
        assert not attempts.exists()
        return
    first, second = attempts.read_text().splitlines()
    assert "first" in first and "second" in second
    summaries = tmp_path / "summaries"
    if mode == "rejected":
        first, second = summaries.read_text().splitlines()
        assert "--case-name first" in first and "--case-name second" in second
        outputs = [
            line.split("--json-output ")[1].split()[0] for line in (first, second)
        ]
        assert outputs[0] != outputs[1]
    elif mode == "mixed":
        (summary,) = summaries.read_text().splitlines()
        assert "--case-name first" in summary
    else:
        assert not summaries.exists()
    if step == "macOS Metal compile references":
        checks = (tmp_path / "metal-references.tsv").read_text().splitlines()
        assert [line.partition("\t")[0] for line in checks] == [
            "checked" if mode == "clean" else "rejected",
            "rejected" if mode == "rejected" else "checked",
        ]
