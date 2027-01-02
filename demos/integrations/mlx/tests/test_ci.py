import ast
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import yaml

from demos.integrations.mlx import ci_native
from demos.integrations.mlx.ci_conditions import job_condition
from demos.integrations.mlx.ci_leg_guard import (
    LEG_SELECTED,
    leg_environment,
    leg_runner,
    unselected,
)
from demos.integrations.mlx.tests.upstream_checkouts import (
    KERNEL_TREE,
    fetches,
    upstream_fetches,
)
from tests import workflow_text
from tests.test_ci_workflows import (
    RUNNER_OSES,
    _matrix_values,
    _workflow_event_paths,
    _workflow_job_section,
    _workflow_texts,
)
from tests.test_translator.test_atomic_store_runtime import REQUIRE_ENV as STORE_ENV
from tests.test_translator.test_storage_word_views import REQUIRE_ENV as WORD_VIEW_ENV

ROOT = Path(__file__).resolve().parents[4]
WORKFLOW_DIR = ROOT / ".github/workflows"


FRONTIER_ACCOUNTING = ROOT / "demos" / "integrations" / "mlx" / "frontier_accounting.py"
DIRECTX_TOOLS = ROOT / "demos" / "integrations" / "mlx" / "install_directx_tools.ps1"
DIRECTX_TOOLS_STEP = "./demos/integrations/mlx/install_directx_tools.ps1"
REFERENCE_WARP = ROOT / "demos" / "integrations" / "mlx" / "select_reference_warp.ps1"
REFERENCE_WARP_STEP = "./demos/integrations/mlx/select_reference_warp.ps1"


def _frontier_accounting_script(workflow):
    """The frontier accounting script, after checking that the porting job runs it."""
    step = workflow_text.workflow_step_section(
        _workflow_job_section(workflow, "mlx-metal-porting"),
        "Verify MLX frontier accounting",
    )
    assert "run: python -m demos.integrations.mlx.frontier_accounting" in step
    return FRONTIER_ACCOUNTING.read_text(encoding="utf-8")


def test_mlx_workflow_stays_below_the_size_github_accepts():
    """GitHub rejects an oversized workflow file without running any of its jobs.

    The run fails as a "workflow file issue" with no jobs, so ``MLX validation result``
    never reports. A 505,212-byte file ran and a 532,712-byte one was rejected; long
    checks belong in modules the steps run, not in inline scripts.
    """
    size = (WORKFLOW_DIR / "demo-project-testing.yml").stat().st_size
    assert size < 500_000, size


def test_directx_workers_inherit_the_compiler_before_the_pinned_dxc():
    workflow = yaml.safe_load((WORKFLOW_DIR / "demo-project-testing.yml").read_text())
    for name, job in workflow["jobs"].items():
        steps = job.get("steps", ())
        installers = [step for step in steps if step.get("run") == DIRECTX_TOOLS_STEP]
        if not installers:
            continue
        [compiler] = [
            step
            for step in steps
            if step.get("uses", "").startswith("ilammy/msvc-dev-cmd@")
        ]
        assert compiler["if"] == "runner.os == 'Windows'", name
        assert compiler["with"]["arch"] == "x64", name
        assert steps.index(compiler) < steps.index(installers[0]), name


def test_every_pinned_directx_tools_step_runs_the_one_checked_installer():
    """The Windows legs share one installer, so its pins cannot drift per job."""

    workflow = yaml.safe_load((WORKFLOW_DIR / "demo-project-testing.yml").read_text())
    steps = [
        (name, step)
        for name, job in workflow["jobs"].items()
        for step in job.get("steps", ())
        if step.get("name") == "Install pinned DirectX tools"
    ]
    assert len(steps) == 12
    for name, step in steps:
        assert step["shell"] == "pwsh", name
        assert step["run"] == DIRECTX_TOOLS_STEP, name
        assert step.get("if", "runner.os == 'Windows'") == "runner.os == 'Windows'"
        job_steps = workflow["jobs"][name]["steps"]
        assert job_steps.index(step) > next(
            index
            for index, item in enumerate(job_steps)
            if str(item.get("uses", "")).startswith("actions/checkout@")
        ), name
    script = DIRECTX_TOOLS.read_text(encoding="utf-8")
    assert script.splitlines()[4] == '$ErrorActionPreference = "Stop"'
    for archive, digest in (
        (
            "DirectXShaderCompiler/releases/download/v1.9.2602.24/dxc_2026_05_27.zip",
            "cf658aacf070d3045e31b8f1f8a696c2945f37c1095019481ef7c513368db3b4",
        ),
        (
            "microsoft.direct3d.warp/1.0.21/microsoft.direct3d.warp.1.0.21.nupkg",
            "ea44b77eb30eec14427193e20f40cdb2e4c31ed11ab39cb880538fdf4bac2681",
        ),
    ):
        assert archive in script
        request = next(line for line in script.splitlines() if archive in line)
        assert "-MaximumRetryCount 3 " in request
        assert "-RetryIntervalSec 5 " in request
        # Each archive is checked before anything is expanded from it.
        assert script.index(archive) < script.index(digest)
        assert script.index(digest) < script.index(
            "Expand-Archive", script.index(digest)
        )
    assert script.index("ea44b77eb30e") < script.index("Copy-Item")


def test_same_run_artifact_lookups_retry_transient_api_errors():
    jobs = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])["jobs"]
    selectors = set()
    for job in jobs.values():
        for step in job.get("steps", []):
            if step.get("id") not in {"host-artifact", "row-artifacts"}:
                continue
            selectors.add(step["name"])
            assert step["uses"].startswith("actions/github-script@")
            assert step["with"]["retries"] == 3
            assert "retry-exempt-status-codes" not in step["with"]
            assert "continue-on-error" not in step
    assert selectors == {
        "Select same-run host packages",
        "Select same-run integer64 packages",
        "Select same-run row shards",
    }


def test_host_package_downloads_unpack_outside_the_artifact_stream():
    """Windows extraction stalls the 30 s blob stream, so unpack in a later step."""
    jobs = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])["jobs"]
    consumers = {}
    for name, job in jobs.items():
        steps = job.get("steps", [])
        for index, step in enumerate(steps):
            with_ = step.get("with") or {}
            if with_.get("artifact-ids") != "${{ steps.host-artifact.outputs.id }}":
                continue
            assert step["uses"].startswith("actions/download-artifact@")
            assert with_["merge-multiple"] is True
            assert with_["skip-decompress"] is True
            unpack = steps[index + 1]
            assert unpack["name"] == "Unpack same-run host package"
            assert unpack["run"] == (
                "python -m demos.integrations.mlx.portable_host.unpack_artifact "
                + with_["path"]
            )
            assert "if" not in unpack and "continue-on-error" not in unpack
            consumers[name] = with_["path"]
    assert consumers == {
        "small-row-reductions": ".mlx-portable-small-rows/base",
        "upstream-ops-host": ".mlx-portable-upstream-ops/base",
        "half-host": ".mlx-portable-half/base",
        "quantized-host": ".mlx-portable-quantized/base",
        "quantized-upstream-host": ".mlx-portable-quantized/base",
        "integer64-host": ".mlx-portable-integer64/base",
        "slice-update-host": ".mlx-portable-slice-update/base",
        "scatter-host": ".mlx-portable-scatter/base",
        "conv-host": ".mlx-portable-conv/base",
        "reductions": ".mlx-portable-reductions/base",
    }


@pytest.mark.parametrize("family", ["column", "row"])
def test_checked_reductions_require_native_execution_on_existing_platform_jobs(family):
    workflow = _workflow_texts()["demo-project-testing.yml"]
    job = yaml.safe_load(workflow)["jobs"]["portable-host"]
    step = next(
        item
        for item in job["steps"]
        if item.get("name") == "Validate pinned checked reductions"
    )
    assert (
        step["if"]
        == "${{ !cancelled() && steps.pinned-upstream.outcome == 'success' }}"
    )
    assert step["env"][f"CROSTL_REQUIRE_MLX_CHECKED_{family.upper()}S"] == "1"
    assert step["env"]["CROSTL_MLX_CURRENT_TARGET"] == "${{ matrix.target }}"
    assert "--timeout-seconds 420" in step["run"]
    assert "pytest -q -n auto" in step["run"]
    assert (
        f"demos/integrations/mlx/tests/kernels/test_checked_{family}s.py" in step["run"]
    )
    assert "continue-on-error" not in step
    assert not re.search(
        r"(?:^|\s)(?:-k|-m|--maxfail)(?:\s|=)", step["run"].split("pytest", 1)[1]
    )
    assert "--junitxml=.mlx-portable-host/checked-reductions/results.xml" in step["run"]


def _assert_workflow_triggers(workflow, path):
    assert (ROOT / path).is_file(), path
    for event in ("pull_request", "push"):
        patterns = _workflow_event_paths(workflow, event)
        assert any(fnmatchcase(path, pattern) for pattern in patterns), (event, path)


def test_project_demo_has_one_workflow_and_local_test_ownership():
    assert not list(WORKFLOW_DIR.glob("mlx-*.yml"))
    assert not list((ROOT / "tests").rglob("test_mlx_*.py"))
    assert not list((ROOT / "tests/fixtures").rglob("mlx_*"))
    assert not list((ROOT / "tests/fixtures").rglob("mlx"))
    assert (WORKFLOW_DIR / "demo-project-testing.yml").is_file()
    assert (ROOT / "demos/integrations/mlx/tests/host").is_dir()
    assert (ROOT / "demos/integrations/mlx/tests/kernels").is_dir()
    for directory in ("runtime_verification", "project_porting"):
        assert (ROOT / "demos/integrations/mlx/fixtures" / directory).is_dir()


def test_pinned_binary_step_selects_every_native_case_without_portable_duplicates():
    workflow = _workflow_texts()["demo-project-testing.yml"]
    job = yaml.safe_load(workflow)["jobs"]["portable-host"]
    step = next(
        s for s in job["steps"] if s.get("name") == "Validate pinned native binary math"
    )
    command = step["run"]
    assert "--dist load --maxschedchunk=1" in command
    assert "--timeout-seconds 900" in command
    assert "-n auto" in command
    assert (
        step["if"]
        == "${{ !cancelled() && steps.pinned-upstream.outcome == 'success' }}"
    )
    tokens = shlex.split(command.replace("\\\n", " "))
    selected = [token for token in tokens if ".py::test_" in token]
    assert len(selected) == len(set(selected)) == 11
    # Keep the long integer batch away from the tail, where a worker can sit idle.
    assert [token.split("::")[0].rsplit("/", 1)[1] for token in selected[:3]] == [
        "test_current_integer_remainder.py",
        "test_current_floating_binary.py",
        "test_current_binary_shapes.py",
    ]
    modules = {token.split("::")[0] for token in selected}
    expected_modules = {
        "tests/test_translator/test_struct_buffer_layouts.py",
        "tests/test_translator/test_buffer_requirements.py",
        "tests/test_translator/test_native_loader_dispatch_integration.py",
    }
    expected_modules.update(
        f"demos/integrations/mlx/tests/kernels/test_current_{name}.py"
        for name in (
            "complex_power",
            "complex_logaddexp",
            "binary_shapes",
            "half_remainder",
            "floating_remainder",
            "integer_remainder",
            "floating_binary",
        )
    )
    assert modules == expected_modules
    discovered = set()
    for module in modules:
        for node in ast.parse((ROOT / module).read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name.endswith(
                ("_native_parity", "_native_loader", "_native_readback", "_on_device")
            ):
                discovered.add(f"{module}::{node.name}")
    assert set(selected) == discovered
    assert not any(
        token.endswith(".py") for token in tokens if token.startswith("tests/")
    )


def test_current_attention_runs_in_the_native_jobs_and_retains_evidence():
    workflow = _workflow_texts()["demo-project-testing.yml"]
    jobs = yaml.safe_load(workflow)["jobs"]
    job = jobs["mlx-current-gemm-parity"]
    names = [step.get("name") for step in job["steps"]]
    step = job["steps"][names.index("Prove current MLX steel attention native parity")]
    path = "demos/integrations/mlx/tests/kernels/test_current_attention.py"
    assert workflow.count(path) == 1
    assert path in step["run"]
    porting = [step.get("name") for step in jobs["mlx-metal-porting"]["steps"]]
    assert not [name for name in porting if "attention native" in name]
    # A leg the merge-queue plan did not select skips the proof.
    assert step["if"] == (
        "matrix.family == 'steel-attention' && env.MLX_LEG_SELECTED == 'true'"
    )
    assert "continue-on-error" not in step
    from tests.ci_helpers import CURRENT_PARITY_TARGET

    assert job["env"]["CROSTL_MLX_CURRENT_TARGET"] == CURRENT_PARITY_TARGET
    assert "CROSTL_MLX_CURRENT_TARGET" not in step["env"]
    assert "CROSTL_MLX_CURRENT_TARGET" not in step["run"]
    assert step["env"]["CROSTL_REQUIRE_MLX_CURRENT_ATTENTION"] == "1"
    assert job["env"]["CROSTL_MLX_CURRENT_ROOT"].endswith("/mlx-current-tree-upstream")
    assert (
        step["env"]["CROSTL_MLX_CURRENT_ATTENTION_SHARD_INDEX"] == "${{ matrix.shard }}"
    )
    assert step["env"]["CROSTL_MLX_CURRENT_ATTENTION_SHARD_COUNT"] == "3"
    assert job["env"]["EGL_PLATFORM"] == "surfaceless"
    assert job["env"]["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert job["env"]["PYOPENGL_PLATFORM"] == "egl"
    # Each worker translates the entries of its xdist groups once.
    assert "-n auto --dist loadgroup" in step["run"]
    assert "--junitxml=mlx-current-results/${{ matrix.group }}.xml" in step["run"]
    groups = [
        item
        for item in job["strategy"]["matrix"]["include"]
        if item["family"] == "steel-attention"
    ]
    assert groups == [
        {
            "group": f"steel-attention-{index}",
            "family": "steel-attention",
            "shard": index,
        }
        for index in range(3)
    ]
    # The job's last step retains every group's results.
    from tests.ci_helpers import CURRENT_PARITY_UPLOAD

    assert names[-1] == CURRENT_PARITY_UPLOAD
    _assert_workflow_triggers(workflow, path)


def test_full_gemm_uses_existing_native_jobs_and_retains_evidence():
    workflow = _workflow_texts()["demo-project-testing.yml"]
    job = yaml.safe_load(workflow)["jobs"]["mlx-metal-porting"]
    step = next(
        s
        for s in job["steps"]
        if s.get("name") == "Prove current MLX GEMM native execution"
    )
    path = "demos/integrations/mlx/tests/kernels/test_current_gemm.py"
    assert workflow.count(path) == 1
    assert path in step["run"]
    assert "if" not in step
    assert step["env"]["CROSTL_MLX_CURRENT_TARGET"] == (
        "${{ runner.os == 'Windows' && 'directx' || runner.os == 'Linux' && 'opengl'"
        " || 'metal' }}"
    )
    assert step["env"]["EGL_PLATFORM"] == "surfaceless"
    assert step["env"]["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert step["env"]["PYOPENGL_PLATFORM"] == "egl"
    assert step["env"]["CROSTL_REQUIRE_MLX_CURRENT_GEMM"] == "1"
    assert step["env"]["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "2"
    assert step["env"]["CROSTL_MLX_CURRENT_ROOT"].endswith("/mlx-current-tree-upstream")
    assert "--timeout-seconds 600" in step["run"]
    assert (
        "-n auto" in step["run"] and "--basetemp=mlx-gemm-results/pytest" in step["run"]
    )
    assert "--junitxml=mlx-gemm-results/results.xml" in step["run"]
    assert "continue-on-error" not in step
    upload = next(
        s
        for s in job["steps"]
        if s.get("name") == "Upload current MLX GEMM native evidence"
    )
    assert upload["if"] == "always()"
    assert upload["with"]["name"] == "mlx-gemm-${{ runner.os }}"
    assert upload["with"]["path"] == "mlx-gemm-results"
    assert upload["with"]["if-no-files-found"] == "error"
    assert upload["with"]["include-hidden-files"] is True
    assert (
        job["env"]["MLX_CURRENT_TREE_COMMIT"]
        == "9c3d35571ac450a8ecf5c17b4d0e3fac52c08bc8"
    )
    _assert_workflow_triggers(workflow, path)


def test_precise_atan2_uses_existing_native_arctangent_gate():
    workflow = _workflow_texts()["demo-project-testing.yml"]
    job = yaml.safe_load(workflow)["jobs"]["portable-host"]
    step = next(
        s for s in job["steps"] if s.get("name") == "Validate pinned arctangent"
    )
    selector = (
        "tests/test_translator/test_metal_precise_atan2.py::test_precise_atan2_executes"
    )
    assert workflow.count(selector) == 1
    assert selector in step["run"]
    assert step["env"]["CROSTL_REQUIRE_METAL_PRECISE_ATAN2"] == "1"
    assert step["env"]["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "2"
    assert "--timeout-seconds 180" in step["run"]
    assert "pytest -q -n auto" in step["run"]
    assert (
        step["if"]
        == "${{ !cancelled() && steps.pinned-upstream.outcome == 'success' }}"
    )
    assert "continue-on-error" not in step


def test_windows_host_qualification_preserves_required_workloads():
    workflow = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])
    job = workflow["jobs"]["portable-host"]
    assert job["strategy"]["matrix"] == {
        "include": [
            {"os": "ubuntu-24.04", "target": "opengl"},
            {"os": "windows-2025", "target": "directx"},
            {"os": "xcode-27", "target": "metal"},
            {
                "os": "windows-2025",
                "target": "directx",
                "warp_qualification": "1.0.13",
            },
        ]
    }
    assert job["strategy"]["fail-fast"] is False
    assert "continue-on-error" not in job
    assert job["timeout-minutes"] == 360
    assert "WARP {0} qualification" in job["name"]
    assert job["env"]["MLX_COMMIT"] == "9c3d35571ac450a8ecf5c17b4d0e3fac52c08bc8"
    assert not any("warp_qualification" in str(value) for value in job["env"].values())
    steps = {step.get("name"): step for step in job["steps"]}
    install = steps["Install pinned DirectX tools"]
    assert install["if"] == "runner.os == 'Windows'"
    assert install["run"] == DIRECTX_TOOLS_STEP
    assert "microsoft.direct3d.warp/1.0.21/" in DIRECTX_TOOLS.read_text(
        encoding="utf-8"
    )
    selection = steps["Select isolated WARP qualification runtime"]
    assert selection["if"] == (
        "runner.os == 'Windows' && matrix.warp_qualification == '1.0.13'"
    )
    assert selection["timeout-minutes"] == 2
    assert selection["shell"] == "pwsh"
    assert job["steps"].index(install) < job["steps"].index(selection)
    assert job["steps"].index(selection) < job["steps"].index(
        steps["Validate platform host ABI"]
    )
    script = selection["run"]
    for value in (
        "microsoft.direct3d.warp/1.0.13/",
        "63231c48b0573ba4c078f69cd10a4059a0fee3427107b8219e5e80ab75bd304b",
        "0621056518e047fd2fa9f75f03a49fed42d7158dee77c11c441cd34d32e93638",
        "e79c10550449365adf0a9393d97a0df69941e671ab6e952a78d92da066517ca3",
        "-TimeoutSec 30",
        "$selectedDigest -ne $libraryDigest",
        "replacesRequiredGate = $false",
        ".mlx-portable-host/runtime-qualification.json",
    ):
        assert value in script
    assert script.index("installation identity") < script.index("Invoke-WebRequest")
    assert script.index("archive checksum") < script.index("Expand-Archive")
    assert script.index("library checksum") < script.index("Copy-Item")
    assert script.index("selection failed") < script.index("ConvertTo-Json")
    comparison = steps["Compare WARP arithmetic across codegen revisions"]
    assert "!matrix.warp_qualification" in comparison["if"]
    identity = steps["Verify Windows host runtime identity"]
    upload = steps["Retain native execution evidence"]
    assert upload["if"] == "always()"
    assert upload["with"]["name"] == (
        "mlx-portable-host-${{ matrix.target }}"
        "${{ matrix.warp_qualification && "
        "format('-warp-{0}-qualification', matrix.warp_qualification) || '' }}"
        "-${{ github.run_attempt }}"
    )
    assert upload["with"]["include-hidden-files"] is True
    for step in job["steps"]:
        assert "continue-on-error" not in step
        if step not in (selection, comparison, identity, upload):
            assert "warp_qualification" not in json.dumps(step)
    assert "if" not in steps["Validate collective helper arguments"]


def test_host_pipeline_uses_explicit_prerequisites_without_waiving_other_failures():
    job = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])["jobs"][
        "portable-host"
    ]
    steps = {step.get("name"): step for step in job["steps"]}
    assert steps["Validate portable host contracts"]["id"] == "portable-host-contracts"
    assert steps["Validate platform host ABI"]["id"] == "platform-host-abi"
    assert steps["Validate portable host contracts"]["if"] == "runner.os == 'Linux'"
    assert steps["Validate platform host ABI"]["if"] == "runner.os != 'Linux'"
    identity = steps["Verify Windows host runtime identity"]
    assert identity["id"] == "host-warp-identity"
    assert identity["timeout-minutes"] == 1
    assert identity["if"] == (
        "${{ !cancelled() && runner.os == 'Windows' && "
        "steps.platform-host-abi.outcome == 'success' }}"
    )
    assert (
        "matrix.warp_qualification == '1.0.13'" in identity["env"][
            "EXPECTED_WARP_SHA256"
        ]
    )
    for digest in (
        "0621056518e047fd2fa9f75f03a49fed42d7158dee77c11c441cd34d32e93638",
        "e79c10550449365adf0a9393d97a0df69941e671ab6e952a78d92da066517ca3",
    ):
        assert digest in identity["env"]["EXPECTED_WARP_SHA256"]
    prepare = steps["Checkout and prepare pinned upstream MLX"]
    assert prepare["id"] == "pinned-upstream"
    assert " ".join(prepare["if"].split()) == (
        f"${{{{ !cancelled() && {ci_native.FULL_TIER} && "
        "(steps.portable-host-contracts.outcome == 'success' || "
        "(runner.os == 'macOS' && steps.platform-host-abi.outcome == 'success') || "
        "steps.host-warp-identity.outcome == 'success') }}"
    )
    build = steps["Build adapted upstream MLX"]
    packages = steps["Translate unchanged upstream kernels"]
    execute = steps["Execute upstream tests on the translated backend"]
    assert build["id"] == "host-build" and packages["id"] == "host-packages"
    for step, deadline in ((build, 1800), (packages, 2400)):
        assert step["if"] == (
            "${{ !cancelled() && steps.pinned-upstream.outcome == 'success' }}"
        )
        assert f"--timeout-seconds {deadline}" in step["run"]
    assert " ".join(execute["if"].split()) == (
        "${{ !cancelled() && steps.host-build.outcome == 'success' && "
        "steps.host-packages.outcome == 'success' }}"
    )
    assert "--timeout-seconds 4000" in execute["run"]
    assert (
        "--cast-batches --large-copies --binary-batches --unary-batches" in execute[
            "run"
        ]
    )
    assert job["steps"].index(steps["Validate collective helper arguments"]) < job[
        "steps"
    ].index(identity)
    assert [
        job["steps"].index(step)
        for step in (identity, prepare, build, packages, execute)
    ] == sorted(
        job["steps"].index(step)
        for step in (identity, prepare, build, packages, execute)
    )
    assert all("continue-on-error" not in step for step in job["steps"])
    assert steps["Retain native execution evidence"]["if"] == "always()"


def test_independent_native_batches_require_setup_not_other_numerical_results():
    job = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])["jobs"][
        "portable-host"
    ]
    steps = job["steps"]
    by_name = {step.get("name"): step for step in steps}
    identity = by_name["Verify Windows host runtime identity"]
    prepare = by_name["Checkout and prepare pinned upstream MLX"]
    comparison = by_name["Compare WARP arithmetic across codegen revisions"]
    assert steps.index(comparison) + 1 == steps.index(identity)
    general = steps[steps.index(identity) + 1 : steps.index(prepare)]
    assert [step["name"] for step in general] == [
        "Validate exact partial subgroup execution",
        "Validate source wave argument conversions",
        "Validate exact dispatch regions",
        "Validate lossless float storage",
        "Validate ordered loop updates",
        "Validate member array deduction",
        "Validate generic vector constructors",
        "Validate mixed-width integer arithmetic",
        "Validate Metal argument inference",
        "Validate MetalPerformancePrimitives matmul2d lowering",
        "Validate native scalar math",
        "Validate DirectX half conversions",
        "Validate DirectX float atomics",
        "Validate DirectX software reductions",
        "Validate binary32 arithmetic",
    ]
    for step in general:
        if step["name"].startswith("Validate DirectX"):
            assert step["if"] == (
                "${{ !cancelled() && runner.os == 'Windows' && "
                "steps.host-warp-identity.outcome == 'success' }}"
            )
        else:
            # Only the step that prepares the MLX sources needs the full tier.
            assert " ".join(step["if"].split()) == " ".join(
                prepare["if"].replace(f"{ci_native.FULL_TIER} &&", "").split()
            )
    pinned = steps[
        steps.index(prepare) + 1 : steps.index(by_name["Build adapted upstream MLX"])
    ]
    selected = {
        "Validate pinned checked reductions": None,
        "Validate pinned gather loops": None,
        "Compile pinned DirectX gated-delta backward entry": "Windows",
        "Execute pinned DirectX gated-delta gradients": "Windows",
        "Execute pinned portable attention row dots": None,
        "Execute pinned OpenGL attention derivatives": "Linux",
        "Execute pinned DirectX attention derivatives": "Windows",
        "Validate pinned unary arithmetic": None,
        "Validate pinned inverse hyperbolic cosine": None,
        "Validate pinned arctangent": None,
        "Validate pinned comparison arithmetic": None,
        "Validate pinned copy layouts": None,
        "Validate pinned native binary math": None,
        "Validate pinned real power": None,
        "Execute pinned resident attention reductions": None,
    }
    assert [step["name"] for step in pinned] == list(selected)
    for step in pinned:
        target_os = selected[step["name"]]
        platform = f"runner.os == '{target_os}' && " if target_os else ""
        assert step["if"] == (
            "${{ !cancelled() && "
            + platform
            + "steps.pinned-upstream.outcome == 'success' }}"
        )
    for step in [*general, *pinned]:
        assert "continue-on-error" not in step
        assert "tools/run_bounded_command.py --timeout-seconds" in step["run"]
        assert "-n auto" in step["run"] and "set -euo pipefail" in step["run"]
        assert any(key.startswith("CROSTL_REQUIRE_") for key in step["env"])


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell is not installed")
@pytest.mark.parametrize("version", ["required", "qualification"])
@pytest.mark.parametrize(
    "failure", [None, "missing", "directory", "changed", "empty-digest"]
)
def test_host_runtime_recheck_rejects_missing_or_changed_libraries(
    tmp_path, version, failure
):
    job = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])["jobs"][
        "portable-host"
    ]
    step = next(s for s in job["steps"] if s.get("id") == "host-warp-identity")
    script = tmp_path / "verify-runtime.ps1"
    script.write_text(step["run"], encoding="utf-8")
    python_root = tmp_path / "python"
    python_root.mkdir()
    library = python_root / "d3d10warp.dll"
    payload = (version + " runtime fixture").encode()
    if failure == "directory":
        library.mkdir()
    elif failure != "missing":
        library.write_bytes(
            b"wrong runtime fixture" if failure == "changed" else payload
        )
    evidence = tmp_path / ".mlx-portable-host"
    evidence.mkdir()
    expected = hashlib.sha256(payload).hexdigest()
    env = dict(
        os.environ, pythonLocation=str(python_root), EXPECTED_WARP_SHA256=expected
    )
    if failure == "empty-digest":
        env["EXPECTED_WARP_SHA256"] = ""
    result = subprocess.run(
        [shutil.which("pwsh"), "-NoProfile", "-NonInteractive", "-File", str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        # PowerShell cold starts on shared runners have exceeded 15 s.
        timeout=120,
    )
    receipt = evidence / "host-runtime-identity.json"
    if failure:
        assert result.returncode != 0, result.stdout + result.stderr
        assert not receipt.exists()
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads(receipt.read_text(encoding="utf-8-sig")) == {
            "library": str(library),
            "sha256": expected,
            "replacesRequiredGate": False,
        }
    if library.is_file():
        assert library.read_bytes() == (
            b"wrong runtime fixture" if failure == "changed" else payload
        )


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell is not installed")
@pytest.mark.parametrize(
    "failure",
    (
        None,
        "original",
        "download",
        "archive",
        "missing-library",
        "library",
        "selection",
    ),
)
def test_windows_host_qualification_selection_fails_closed(tmp_path, failure):
    workflow = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])
    selection = next(
        step
        for step in workflow["jobs"]["portable-host"]["steps"]
        if step.get("name") == "Select isolated WARP qualification runtime"
    )
    original = b"required runtime fixture"
    qualified = b"qualification runtime fixture"
    digest = lambda value: hashlib.sha256(value).hexdigest()
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr(
            (
                "missing.dll"
                if failure == "missing-library"
                else "build/native/bin/x64/d3d10warp.dll"
            ),
            b"incorrect library" if failure == "library" else qualified,
        )
    archive_digest = digest(archive.read_bytes())
    if failure == "archive":
        with archive.open("ab") as stream:
            stream.write(b"changed archive")
    script = selection["run"]
    for pinned, fixture in (
        (
            "e79c10550449365adf0a9393d97a0df69941e671ab6e952a78d92da066517ca3",
            digest(original),
        ),
        (
            "63231c48b0573ba4c078f69cd10a4059a0fee3427107b8219e5e80ab75bd304b",
            archive_digest,
        ),
        (
            "0621056518e047fd2fa9f75f03a49fed42d7158dee77c11c441cd34d32e93638",
            digest(qualified),
        ),
    ):
        assert script.count(pinned) == 1
        script = script.replace(pinned, fixture)
    bootstrap = r"""
function Invoke-WebRequest {
    param([string]$Uri, [string]$OutFile, [int]$TimeoutSec)
    if ($Uri -ne "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.warp/1.0.13/microsoft.direct3d.warp.1.0.13.nupkg" -or $TimeoutSec -ne 30) {
        throw "Unexpected download request."
    }
    if ($env:CROSTL_WARP_TEST_FAILURE -eq "download") { throw "Download failed." }
    [System.IO.File]::Copy($env:CROSTL_WARP_TEST_ARCHIVE, $OutFile)
}
if ($env:CROSTL_WARP_TEST_FAILURE -eq "selection") {
    function Copy-Item {
        param([string]$Path, [string]$Destination, [switch]$Force)
        [System.IO.File]::WriteAllText($Destination, "incorrect installed library")
    }
}
"""
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    python_root = tmp_path / "python"
    python_root.mkdir()
    installed = python_root / "d3d10warp.dll"
    installed.write_bytes(b"incorrect original" if failure == "original" else original)
    evidence = tmp_path / ".mlx-portable-host"
    evidence.mkdir()
    script_path = tmp_path / "select-runtime.ps1"
    script_path.write_text(
        bootstrap + script + '\n"ready" | Set-Content ".mlx-portable-host/ready.txt"\n'
    )
    env = dict(os.environ)
    env.update(
        RUNNER_TEMP=str(runner_temp),
        pythonLocation=str(python_root),
        CROSTL_WARP_TEST_ARCHIVE=str(archive),
        CROSTL_WARP_TEST_FAILURE=failure or "",
        GITHUB_EVENT_NAME="workflow_dispatch",
    )
    result = subprocess.run(
        [
            shutil.which("pwsh"),
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(script_path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    receipt = evidence / "runtime-qualification.json"
    if failure:
        assert result.returncode != 0, result.stdout + result.stderr
        assert not receipt.exists() and not (evidence / "ready.txt").exists()
        if failure not in ("original", "selection"):
            assert installed.read_bytes() == original
        return
    assert result.returncode == 0, result.stdout + result.stderr
    assert installed.read_bytes() == qualified
    assert (evidence / "ready.txt").is_file()
    assert json.loads(receipt.read_text(encoding="utf-8-sig")) == {
        "qualificationVersion": "1.0.13",
        "archiveSHA256": archive_digest,
        "originalDLLSHA256": digest(original),
        "qualificationDLLSHA256": digest(qualified),
        "replacesRequiredGate": False,
    }


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell is not installed")
@pytest.mark.parametrize("event", ["pull_request", "push", "schedule"])
@pytest.mark.parametrize("exit_code", [0, 1, 124])
def test_automatic_windows_comparison_keeps_runtime_and_failure_status(
    tmp_path, event, exit_code
):
    workflow = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])
    step = next(
        item
        for item in workflow["jobs"]["portable-host"]["steps"]
        if item.get("name") == "Compare WARP arithmetic across codegen revisions"
    )
    assert step["timeout-minutes"] == 8 and not step.get("continue-on-error")
    bootstrap = r"""
function Invoke-WebRequest { throw "Automatic comparison must not download a runtime." }
function Copy-Item { throw "Automatic comparison must not replace a runtime." }
"""
    # A native executable preserves '--'; PowerShell functions consume it.
    executable = sys.executable.replace("'", "''")
    bootstrap += f"Set-Alias python '{executable}'\n"
    command = tmp_path / "tools/run_bounded_command.py"
    command.parent.mkdir()
    command.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "assert os.environ['CROSTL_REQUIRE_DIRECTX_TOOL_DEBUG_COMPARISON'] == '1'\n"
        "assert os.environ['CROSTL_REQUIRE_DIRECTX_WAVE_SIZE_COMPARISON'] == '1'\n"
        "Path('arguments.json').write_text(json.dumps(sys.argv))\n"
        "raise SystemExit(int(os.environ['CROSTL_TEST_EXIT_CODE']))\n"
    )
    script = tmp_path / "compare.ps1"
    script.write_text(bootstrap + step["run"])
    result = subprocess.run(
        [shutil.which("pwsh"), "-NoProfile", "-NonInteractive", "-File", str(script)],
        cwd=tmp_path,
        env=dict(
            os.environ, GITHUB_EVENT_NAME=event, CROSTL_TEST_EXIT_CODE=str(exit_code)
        ),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == exit_code, result.stdout + result.stderr
    arguments = json.loads(
        (tmp_path / "arguments.json").read_text(encoding="utf-8-sig")
    )
    assert (tmp_path / arguments[0]).resolve() == command.resolve()
    assert arguments[1:] == [
        "--timeout-seconds",
        "180",
        "--label",
        "WARP pipeline mode comparison",
        "--",
        "python",
        "-m",
        "pytest",
        "-q",
        "-n",
        "auto",
        "--basetemp=.mlx-portable-host/warp-pipeline-comparison/pytest",
        "--junitxml=.mlx-portable-host/warp-pipeline-comparison/results.xml",
        "tests/test_translator/test_directx_pipeline_debug.py",
        "tests/test_translator/test_directx_wave_size.py",
    ]
    assert not (tmp_path / ".mlx-portable-host/warp-codegen-comparison").exists()


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell is not installed")
@pytest.mark.parametrize(
    "failure",
    (
        None,
        "missing-system",
        "original",
        "download",
        "archive",
        "library",
        "system-selection",
        "qualification-selection",
        "system-failure",
        "qualification-failure",
        "timeout",
        "restoration",
    ),
)
def test_windows_runtime_comparison_preserves_gate_and_restores_library(
    tmp_path, failure
):
    workflow = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])
    step = next(
        item
        for item in workflow["jobs"]["portable-host"]["steps"]
        if item.get("name") == "Compare WARP arithmetic across codegen revisions"
    )
    assert step["timeout-minutes"] == 8
    assert "360 - [int][Math]::Ceiling($clock.Elapsed.TotalSeconds)" in step["run"]
    assert "continue-on-error" not in step
    original, system = b"required", b"system"
    digest = lambda value: hashlib.sha256(value).hexdigest()
    script = step["run"]
    assert script.count("$env:SystemRoot") == 1
    script = script.replace("$env:SystemRoot", "$env:CROSTL_WARP_TEST_SYSTEM_ROOT")
    pins = re.findall(
        r'@\{ version = "([\d.]+)"; archiveSHA256 = "([a-f0-9]{64})"; '
        r'dllSHA256 = "([a-f0-9]{64})" \}',
        script,
    )
    assert len(pins) == 10
    replacements = {
        "e79c10550449365adf0a9393d97a0df69941e671ab6e952a78d92da066517ca3": digest(
            original
        )
    }
    archives = {}
    libraries = {"system": system}
    for version, archive_hash, library_hash in pins:
        qualified = f"qualified-{version}".encode()
        libraries[version] = qualified
        archive = tmp_path / f"fixture-{version}.zip"
        with zipfile.ZipFile(archive, "w") as package:
            package.writestr(
                "build/native/bin/x64/d3d10warp.dll",
                b"incorrect" if failure == "library" else qualified,
            )
        replacements[archive_hash] = digest(archive.read_bytes())
        replacements[library_hash] = digest(qualified)
        if failure == "archive":
            with archive.open("ab") as stream:
                stream.write(b"changed archive")
        url = (
            "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.warp/"
            f"{version}/microsoft.direct3d.warp.{version}.nupkg"
        )
        archives[url] = str(archive)
    for pinned, fixture in replacements.items():
        assert script.count(pinned) == 1
        script = script.replace(pinned, fixture)
    bootstrap = r"""
function Invoke-WebRequest {
    param([string]$Uri, [string]$OutFile, [int]$TimeoutSec)
    $archives = $env:CROSTL_WARP_TEST_ARCHIVES | ConvertFrom-Json -AsHashtable
    if (-not $archives.ContainsKey($Uri) -or $TimeoutSec -ne 30) {
        throw "Unexpected download request."
    }
    if ($env:CROSTL_WARP_TEST_FAILURE -eq "download") { throw "Download failed." }
    [System.IO.File]::Copy($archives[$Uri], $OutFile)
}
function Copy-Item {
    param([string]$Path, [string]$Destination, [switch]$Force)
    $failure = $env:CROSTL_WARP_TEST_FAILURE
    if (($failure -eq "system-selection" -and $Path.Contains("System32")) -or
        ($failure -eq "qualification-selection" -and $Path.Replace('\', '/').Contains("build/native")) -or
        ($failure -eq "restoration" -and $Path.EndsWith("warp-required-backup.dll"))) {
        [System.IO.File]::WriteAllText($Destination, "incorrect selection")
    } else {
        [System.IO.File]::Copy($Path, $Destination, $Force.IsPresent)
    }
}
function python {
    param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    $version = [System.IO.File]::ReadAllText((Join-Path $env:pythonLocation "d3d10warp.dll"))
    $Arguments | ConvertTo-Json | Set-Content "$version-arguments.json"
    $global:LASTEXITCODE = 0
    if (($env:CROSTL_WARP_TEST_FAILURE -eq "system-failure" -and $version -eq "system") -or
        ($env:CROSTL_WARP_TEST_FAILURE -eq "qualification-failure" -and $version.StartsWith("qualified-"))) {
        $global:LASTEXITCODE = 1
    }
    if ($env:CROSTL_WARP_TEST_FAILURE -eq "timeout") { $global:LASTEXITCODE = 124 }
}
"""
    for name in ("runner", "python", "windows/System32"):
        (tmp_path / name).mkdir(parents=True)
    installed = tmp_path / "python/d3d10warp.dll"
    installed.write_bytes(b"incorrect" if failure == "original" else original)
    if failure != "missing-system":
        (tmp_path / "windows/System32/d3d10warp.dll").write_bytes(system)
    script_path = tmp_path / "compare-runtime.ps1"
    script_path.write_text(bootstrap + script)
    env = dict(os.environ)
    env.update(
        RUNNER_TEMP=str(tmp_path / "runner"),
        pythonLocation=str(tmp_path / "python"),
        CROSTL_WARP_TEST_SYSTEM_ROOT=str(tmp_path / "windows"),
        CROSTL_WARP_TEST_ARCHIVES=json.dumps(archives),
        CROSTL_WARP_TEST_FAILURE=failure or "",
        GITHUB_EVENT_NAME="workflow_dispatch",
    )
    result = subprocess.run(
        [
            shutil.which("pwsh"),
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(script_path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (result.returncode == 0) == (failure is None), result.stdout + result.stderr
    if failure not in ("original", "restoration"):
        assert installed.read_bytes() == original
    evidence = tmp_path / ".mlx-portable-host/warp-codegen-comparison"
    restoration = evidence / "restoration.json"
    if failure in ("missing-system", "original", "download", "archive", "library"):
        assert not restoration.exists()
        assert not list(tmp_path.glob("*-arguments.json"))
        return
    receipt = json.loads(restoration.read_text(encoding="utf-8-sig"))
    assert receipt["originalDLLSHA256"] == digest(original)
    assert (receipt["restoredDLLSHA256"] == digest(original)) == (
        failure != "restoration"
    )
    if failure and failure.endswith("selection"):
        assert not (
            evidence
            / ("system" if failure.startswith("system") else "1.0.13")
            / "runtime-selection.json"
        ).exists()
        return
    assert [record["version"] for record in receipt["comparisons"]] == list(libraries)
    for version, payload in libraries.items():
        selection = json.loads(
            (evidence / version / "runtime-selection.json").read_text(
                encoding="utf-8-sig"
            )
        )
        assert selection["replacesRequiredGate"] is False
        assert selection["comparisonDLLSHA256"] == digest(payload)
        assert selection["originalDLLSHA256"] == digest(original)
        assert Path(selection["sourceLibrary"]).read_bytes() == payload
        arguments = json.loads(
            (tmp_path / (payload.decode() + "-arguments.json")).read_text(
                encoding="utf-8-sig"
            )
        )
        assert (
            arguments.count("-n") == 1
            and arguments[arguments.index("-n") + 1] == "auto"
        )
        pytest_arguments = arguments[arguments.index("pytest") + 1 :]
        assert not any(value in pytest_arguments for value in ("--maxfail", "-k", "-m"))
        selected = [value for value in arguments if value.startswith("tests/")]
        assert selected == [
            "tests/test_translator/test_directx_cooperative_matrix.py::test_precise_scalar_control_executes",
            "tests/test_translator/test_directx_cooperative_matrix.py::test_software_matrix_executes",
            "tests/test_translator/test_directx_narrow_buffer_extents.py::test_narrow_buffer_extent_execute",
        ]


def test_project_demo_triggers_cover_code_without_root_documentation():
    workflow = _workflow_texts()["demo-project-testing.yml"]
    # Pull requests always run the workflow so its result check can be required;
    # ci-plan then skips the MLX jobs for documentation-only changes.
    assert yaml.safe_load(workflow)[True]["pull_request"] == {"branches": ["main"]}
    paths = _workflow_event_paths(workflow, "push")
    assert len(paths) == len(set(paths))
    for path in (
        "crosstl/project/pipeline.py",
        "demos/integrations/mlx/contracts/copy.directx.json",
        "tests/runtime_helpers.py",
        "tools/run_bounded_command.py",
        ".github/actions/install-linux-dxc/action.yml",
        ".github/workflows/demo-project-testing.yml",
        ".pre-commit-config.yaml",
        "conftest.py",
        "pyproject.toml",
    ):
        assert any(fnmatchcase(path, pattern) for pattern in paths), path
    for path in (
        "README.md",
        "docs/source/index.rst",
        ".github/TESTING.md",
        "support/features.json",
        "requirements.txt",
        "requirements-dev.txt",
        "setup.cfg",
    ):
        assert not any(fnmatchcase(path, pattern) for pattern in paths), path


def test_project_demo_has_no_parent_cancellation_or_serialization():
    workflow = _workflow_texts()["demo-project-testing.yml"]
    assert "concurrency" not in yaml.safe_load(workflow)


def test_project_demo_queues_each_job_and_matrix_leg_independently():
    # A push and the scheduled sweep share refs/heads/main. Their waiting
    # legs must have separate groups even with cancel-in-progress disabled.
    workflow = _workflow_texts()["demo-project-testing.yml"]
    jobs = workflow_text.workflow_job_names(workflow)
    assert len(jobs) == 49
    groups = set()
    for name in jobs:
        job = _workflow_job_section(workflow, name)
        section = workflow_text.nested_yaml_section(job, "concurrency", 4)
        expected = (
            "${{ github.workflow }}-${{ github.event_name }}-${{ github.ref }}-" + name
        )
        if workflow_text.nested_yaml_section(job, "matrix", 6):
            expected += "-${{ strategy.job-index }}"
        assert section == [
            "      group: " + expected,
            "      cancel-in-progress: false",
        ]
        assert expected not in groups
        groups.add(expected)


def test_current_tree_parity_jobs_share_one_target_mapping():
    """Every current-tree parity step inherits the jobs' one environment, so
    each runner proves exactly its own target and no step chooses another."""
    from tests.ci_helpers import (
        CURRENT_PARITY_JOBS,
        CURRENT_PARITY_TARGET,
        current_parity_env,
    )

    workflow = _workflow_texts()["demo-project-testing.yml"]
    env = current_parity_env(workflow)
    for line in (
        f"CROSTL_MLX_CURRENT_TARGET: {CURRENT_PARITY_TARGET}",
        "CROSTL_MLX_CURRENT_ROOT: ${{ github.workspace }}/mlx-current-tree-upstream",
        "EGL_PLATFORM: surfaceless",
        'LIBGL_ALWAYS_SOFTWARE: "1"',
        "PYOPENGL_PLATFORM: egl",
        'PYTHONUNBUFFERED: "1"',
    ):
        assert line in env, line
    jobs = yaml.safe_load(workflow)["jobs"]
    for name in CURRENT_PARITY_JOBS:
        job = jobs[name]
        assert job["strategy"]["matrix"]["os"] == [
            "ubuntu-latest",
            "windows-latest",
            "macOS-latest",
        ]
        for step in job["steps"]:
            assert "CROSTL_MLX_CURRENT_TARGET" not in json.dumps(step), step["name"]


def test_current_tree_native_parity_job_runs_each_family_group_once():
    from tests.ci_helpers import (
        CURRENT_PARITY_JOB,
        CURRENT_PARITY_JOBS,
        CURRENT_PARITY_UPLOAD,
        MAX_MATRIX_LEGS,
        bounded_step_deadline,
        current_parity_matrix,
    )

    workflow = _workflow_texts()["demo-project-testing.yml"]
    jobs = yaml.safe_load(workflow)["jobs"]
    job = jobs[CURRENT_PARITY_JOB]
    porting = jobs["mlx-metal-porting"]
    titles = set()
    for name in CURRENT_PARITY_JOBS:
        part = jobs[name]
        part_matrix = part["strategy"]["matrix"]
        assert part["strategy"]["fail-fast"] is False
        assert len(part_matrix["os"]) == len(RUNNER_OSES)
        assert set(part_matrix["os"]) == RUNNER_OSES
        assert len(part_matrix["os"]) * len(part_matrix["group"]) <= MAX_MATRIX_LEGS
        # Every part runs the same steps on the same runners within one
        # deadline; a step runs only in the groups of its own part. Each part
        # runs when the plan selects it, and each leg when the plan selects
        # its group.
        for key in ("needs", "timeout-minutes", "steps"):
            assert part[key] == job[key], (name, key)
        assert part["if"] == job_condition(name), name
        assert part["runs-on"] == leg_runner(name), name
        assert part["env"] == {
            **job["env"],
            LEG_SELECTED: leg_environment(name),
        }, name
        for entry in part_matrix.get("include", []):
            assert entry["group"] in part_matrix["group"], (name, entry)
        assert part["name"].startswith("MLX current-tree ")
        assert part["name"].endswith(" (${{ matrix.os }}, ${{ matrix.group }})")
        titles.add(part["name"])
    assert len(titles) == len(CURRENT_PARITY_JOBS)
    for name in CURRENT_PARITY_JOBS[1:]:
        section = _workflow_job_section(workflow, name)
        assert "    steps: *mlx-current-parity-steps" in section, name
    assert "    steps: &mlx-current-parity-steps" in _workflow_job_section(
        workflow, CURRENT_PARITY_JOB
    )
    matrix = current_parity_matrix(workflow)
    assert len(matrix["group"]) == len(set(matrix["group"]))
    assert matrix["group"] == [
        "elementwise",
        "attention",
        "sequence",
        "backward",
        "ordering",
        "convolution",
        "scan",
        "gemv",
        "gemv-masked",
        "gemv-t-masked",
        "copy-0",
        "copy-1",
        "copy-2",
        "copy-3",
        "copy-4",
        "copy-5",
        "binary-0",
        "binary-1",
        "binary-2",
        "binary-3",
        "binary-4",
        "binary-5",
        "binary-6",
        "binary-7",
        "binary-8",
        "binary-9",
        "binary-10",
        "binary-11",
        "unary-0",
        "unary-1",
        "reduce-0",
        "reduce-1",
        "reduce-2",
        "reduce-3",
        "reduce-4",
        "reduce-5",
        "reduce-6",
        "reduce-7",
        "reduce-8",
        "reduce-9",
        "reduce-10",
        "reduce-11",
        "fft-0",
        "fft-1",
        "fft-2",
        "fft-3",
        "fft-4",
        "quantized",
        "quantized-qmv-0",
        "quantized-qmv-1",
        "quantized-qmv-unaligned-0",
        "quantized-qmv-unaligned-1",
        "quantized-qmv-unaligned-2",
        "quantized-qmv-unaligned-3",
        "quantized-qmv-wide-0",
        "quantized-qmv-wide-1",
        "quantized-qmv-wide-2",
        "quantized-qmv-wide-3",
        "quantized-qmv-wide-4",
        "quantized-qmv-wide-5",
        "quantized-qmv-wide-6",
        "quantized-qmv-wide-7",
        "quantized-qmv-wide-8",
        "quantized-qvm-0",
        "quantized-qvm-1",
        "quantized-qvm-2",
        "quantized-qvm-3",
        "quantized-qvm-split-k-0",
        "quantized-qvm-split-k-1",
        "quantized-qvm-split-k-2",
        "quantized-qvm-split-k-3",
        "quantized-qmm-t-0",
        "quantized-qmm-t-1",
        "quantized-qmm-t-2",
        "quantized-qmm-t-3",
        "quantized-qmm-t-4",
        "quantized-qmm-t-5",
        "quantized-qmm-t-6",
        "quantized-qmm-n-0",
        "quantized-qmm-n-1",
        "quantized-qmm-n-2",
        "quantized-qmm-n-3",
        "quantized-qmm-n-4",
        "quantized-qmm-t-splitk-0",
        "quantized-qmm-t-splitk-1",
        "quantized-qmm-t-splitk-2",
        "quantized-qmm-t-splitk-3",
        "quantized-qmm-t-splitk-4",
        "quantized-gather-qmm-0",
        "quantized-gather-qmm-1",
        "quantized-gather-qmm-2",
        "quantized-gather-qmm-3",
        "quantized-gather-qmm-4",
        "quantized-gather-qmm-5",
        "quantized-gather-qmm-6",
        "quantized-gather-qmm-rhs-0",
        "quantized-gather-qmm-rhs-1",
        "quantized-gather-qmm-rhs-2",
        "quantized-gather-qmm-rhs-3",
        "quantized-gather-qmm-rhs-4",
        "quantized-gather-qmm-rhs-5",
        "quantized-gather-qmm-rhs-6",
        "quantized-qmv-quad-0",
        "quantized-qmv-quad-1",
        "quantized-qmv-quad-2",
        "fp-quantized-qmv-0",
        "fp-quantized-qmv-1",
        "fp-quantized-qmm-0",
        "fp-quantized-qmm-1",
        "fp-quantized-qmm-rhs-0",
        "fp-quantized-qmm-rhs-1",
        "gemm-family-0",
        "gemm-family-1",
        "gemm-family-2",
        "gemm-family-3",
        "gemm-family-4",
        "gemm-splitk-0",
        "gemm-splitk-1",
        "gemm-splitk-2",
        "gemm-splitk-3",
        "gemm-splitk-4",
        "gemm-splitk-5",
        "gemm-splitk-6",
        "gemm-gather-0",
        "gemm-gather-1",
        "gemm-gather-2",
        "gemm-gather-3",
        "gemm-gather-4",
        "gemm-gather-5",
        "gemm-gather-6",
        "steel-conv-0",
        "steel-conv-1",
        "steel-conv-2",
        "steel-conv-3",
        "steel-conv-4",
        "steel-conv-5",
        "steel-conv-general-0",
        "steel-conv-general-1",
        "steel-conv-general-2",
        "gemm-masked-0",
        "gemm-masked-1",
        "gemm-masked-2",
        "gemm-masked-3",
        "gemm-masked-4",
        "gemm-masked-5",
        "gemm-masked-6",
        "gemm-masked-7",
        "gemm-masked-8",
        "gemm-masked-9",
        "gemm-masked-10",
        "gemm-masked-11",
        "gemm-masked-12",
        "gemm-segmented-0",
        "gemm-segmented-1",
        "gemm-segmented-2",
        "gemm-segmented-3",
        "gemm-segmented-4",
        "gemm-segmented-5",
        "gemm-segmented-6",
        "steel-attention-0",
        "steel-attention-1",
        "steel-attention-2",
    ]
    assert job["runs-on"] == leg_runner(CURRENT_PARITY_JOB)
    assert job["if"] == job_condition(CURRENT_PARITY_JOB)
    assert job["name"] == (
        "MLX current-tree native parity (${{ matrix.os }}, ${{ matrix.group }})"
    )
    assert (
        job["env"]["MLX_CURRENT_TREE_COMMIT"]
        == porting["env"]["MLX_CURRENT_TREE_COMMIT"]
    )
    # The job also skips the legs the plan did not select
    # (test_ci_leg_selection.py); these are the steps a selected leg runs.
    steps = unselected(CURRENT_PARITY_JOB, job)["steps"]
    names = [step["name"] for step in steps]
    assert len(names) == len(set(names))
    # The setup steps match the porting job's, so a family sees the same
    # compilers, runtimes and checkout wherever it runs.
    setup = names[: names.index("Checkout current MLX kernel tree") + 1]
    assert setup == [
        "Checkout CrossTL",
        "Setup Python",
        "Install CrossTL",
        "Install macOS Metal Toolchain",
        "Install Linux SPIR-V tools",
        "Install Linux runtime dependencies",
        "Install Windows DirectX Shader Compiler",
        "Install Windows Direct3D runtime dependencies",
        "Install pinned Windows WARP runtime",
        "Checkout current MLX kernel tree",
    ]
    porting_steps = {step["name"]: step for step in porting["steps"]}
    for step in steps[: len(setup)]:
        assert step == porting_steps[step["name"]], step["name"]
    assert names[-1] == CURRENT_PARITY_UPLOAD
    upload = steps[-1]
    assert upload["if"] == "always()"
    assert upload["with"]["name"] == (
        "mlx-current-parity-${{ matrix.os }}-${{ matrix.group }}"
    )
    assert upload["with"]["path"] == "mlx-current-results"
    families = steps[len(setup) : -1]
    assert families
    # A sharded family runs one step in each of its groups. The include list gives
    # every such group its family and shard index, numbered 0 to n - 1.
    shard_groups = {}
    for entry in matrix["include"]:
        assert set(entry) == {"group", "family", "shard"}, entry
        assert entry["group"] in matrix["group"], entry
        assert entry["group"] == f"{entry['family']}-{entry['shard']}", entry
        shard_groups.setdefault(entry["family"], []).append(entry["shard"])
    assert len(matrix["include"]) == len(
        {entry["group"] for entry in matrix["include"]}
    )
    for family, shards in shard_groups.items():
        assert shards == list(range(len(shards))), family
        assert family not in matrix["group"], family
    by_group = {group: [] for group in matrix["group"]}
    stepped_families = set()
    for step in families:
        assert step["name"].startswith("Prove current MLX ")
        assert step["name"] not in porting_steps
        condition = re.fullmatch(
            r"matrix\.(group|family) == '([a-z][a-z0-9-]*)'", step["if"]
        )
        if condition.group(1) == "group":
            by_group[condition.group(2)].append(step)
        else:
            family = condition.group(2)
            assert family not in stepped_families, family
            stepped_families.add(family)
            for shard in shard_groups[family]:
                by_group[f"{family}-{shard}"].append(step)
            assert "${{ matrix.shard }}" in step["env"].values(), step["name"]
        assert "continue-on-error" not in step
        assert "python tools/run_bounded_command.py" in step["run"]
    timeout = job["timeout-minutes"] * 60
    assert timeout <= 360 * 60
    for group, members in by_group.items():
        assert members, group
        for runner_os in ("Linux", "Windows", "macOS"):
            deadline = sum(bounded_step_deadline(step, runner_os) for step in members)
            # Setup and the upload take minutes; keep half an hour in reserve.
            assert deadline + 1800 <= timeout, (group, runner_os)


def test_affine_metal_numerics_reuse_the_complete_source_bundle():
    workflow = _workflow_texts()["demo-project-testing.yml"]
    job = _workflow_job_section(workflow, "mlx-quantized-complete-metal-roundtrip")
    step = workflow_text.workflow_step_section(
        job, "Verify affine Metal numerical roundtrip"
    )
    assert "runs-on: macOS-latest" in job
    assert yaml.safe_load(job)["mlx-quantized-complete-metal-roundtrip"]["needs"] == [
        "ci-plan",
        "mlx-quantized-metal-sources",
    ]
    assert 'MLX_CORPUS_COMMIT: "846d176227a0ac13d2667e58d2bb68b322109ab0"' in job
    assert fetches(job, "$MLX_CORPUS_COMMIT", "mlx-affine-upstream")
    assert '--timeout-seconds 900 --label "Affine Metal roundtrip" --' in step
    assert "python demos/integrations/mlx/prove_quantized_metal.py" in step
    assert "--mlx-root mlx-affine-upstream" in step
    assert "--bundle-root .quantized-metal-sources" in step
    assert (
        "--contract demos/integrations/mlx/contracts/quantized.metal-roundtrip.json"
        in step
    )
    assert "--output-dir .quantized-metal-native/affine" in step
    # Report-mode runs execute drifted entries and name them; strict runs refuse them.
    assert (
        "${{ env.CROSSTL_MLX_PIN_MODE == 'report' && '--allow-drift' || '' }}" in step
    )
    assert "if:" not in step and "continue-on-error" not in step
    assert job.index("Compile every pinned quantized Metal artifact") < job.index(
        "Verify affine Metal numerical roundtrip"
    )
    upload = workflow_text.workflow_step_section(
        job, "Retain quantized Metal native compilation evidence"
    )
    assert "if: always()" in upload and "path: .quantized-metal-native" in upload
    _assert_workflow_triggers(
        workflow, "demos/integrations/mlx/prove_quantized_metal.py"
    )


def test_metal_execution_budget_preserves_all_storage_cases():
    job = _workflow_job_section(_workflow_texts()["demo-project-testing.yml"], "metal")
    step = workflow_text.workflow_step_section(
        job, "Validate Metal byte and vector storage"
    )
    assert '--timeout-seconds 1800 --label "Native Metal storage"' in step
    assert "--dist loadgroup" in step
    assert 'PYTEST_XDIST_AUTO_NUM_WORKERS: "2"' in step
    assert "-k " not in step
    assert "continue-on-error" not in step
    for test in (
        "test_half_buffer_runtime",
        "test_bfloat_buffer_runtime",
        "test_opengl_bfloat_conversion",
        "test_bfloat_constants",
        "test_half_copy_identity",
        "test_metal_narrow_aggregate_runtime",
    ):
        assert f"tests/test_translator/{test}.py" in step
    seconds = sum(int(value) for value in re.findall(r"--timeout-seconds (\d+)", job))
    minutes = int(re.search(r"timeout-minutes: (\d+)", job).group(1))
    assert seconds + 300 <= minutes * 60


@pytest.mark.parametrize("family", ("unary", "binary", "copy", "reduce"))
@pytest.mark.parametrize(
    "target,platform", (("directx", "DirectX"), ("opengl", "OpenGL"))
)
def test_corpus_retains_failure_evidence_without_additional_jobs(
    family, target, platform
):
    workflow = _workflow_texts()["demo-project-testing.yml"]
    job = _workflow_job_section(workflow, f"mlx-{family}-complete-{target}-translation")
    proof = workflow_text.workflow_step_section(
        job, f"Prove current MLX complete {family} family {platform} translation"
    )
    runner = "ubuntu-24.04" if target == "directx" else "ubuntu-latest"
    assert f"runs-on: {runner}" in job
    assert 'CROSTL_KEEP_CORPUS_EVIDENCE: "1"' in proof
    assert "python -m pytest -q -n auto" in proof
    assert f"--junitxml={family}-{target}-junit.xml" in proof
    assert "continue-on-error" not in job
    upload = workflow_text.workflow_step_section(
        job, f"Upload {family} {platform} corpus evidence"
    )
    assert "if: always()" in upload
    assert f"name: mlx-{family}-{target}-corpus-${{{{ matrix.shard_index }}}}" in upload
    assert "mlx-current-upstream/.crosstl-corpus-evidence" in upload
    assert f"{family}-{target}-junit.xml" in upload
    assert "include-hidden-files: true" in upload
    assert "if-no-files-found: error" in upload
    assert "retention-days: 14" in upload


@pytest.mark.parametrize(
    "target,platform", (("directx", "Direct3D"), ("opengl", "OpenGL"))
)
@pytest.mark.parametrize(
    "family,title,results",
    (
        ("softmax", "Softmax", "mlx-softmax-results"),
        ("arg_reduce", "arg-reduce", "demo-results/arg-reduce"),
        ("attention", "scaled-attention", "demo-results/attention"),
        ("gemv", "GEMV", "demo-results/gemv"),
        ("mxfp4", "MXFP4", "demo-results/mxfp4"),
        ("rms_norm", "RMSNorm", "demo-results/normalization/rms_norm"),
        ("rms_norm_vjp", "RMSNorm VJP", "demo-results/normalization/rms_norm_vjp"),
        ("layer_norm", "LayerNorm", "demo-results/normalization/layer_norm"),
        (
            "layer_norm_vjp",
            "LayerNorm VJP",
            "demo-results/normalization/layer_norm_vjp",
        ),
    ),
)
def test_native_loader_evidence_is_retained_in_existing_project_job(
    target, platform, family, title, results
):
    job = _workflow_job_section(
        _workflow_texts()["demo-project-testing.yml"], "mlx-metal-porting"
    )
    revision = "current" if family in {"gemv", "mxfp4"} else "pinned"
    step = workflow_text.workflow_step_section(
        job, f"Prove {revision} MLX {title} {platform} native-loader execution"
    )
    assert 'CROSTL_KEEP_CORPUS_EVIDENCE: "1"' in step
    assert (
        f'CROSTL_REQUIRE_MLX_{family.upper()}_{target.upper()}_NATIVE_LOADER: "1"'
        in step
    )
    assert f"--junitxml={results}/{target}.xml" in step
    assert "python -m pytest -q -n auto" in step
    assert "continue-on-error" not in step
    upload = workflow_text.workflow_step_section(
        job, "Upload MLX project-porting reports"
    )
    assert "if: always()" in upload
    assert "mlx-current-upstream/.crosstl-corpus-evidence" in upload
    assert results in upload
    assert "include-hidden-files: true" in upload


@pytest.mark.parametrize("family", ("unary", "binary", "copy"))
def test_directx_corpus_report_matches_compiler_runner(family):
    report = json.loads(
        (ROOT / "demos/integrations/mlx/expected-gaps.json").read_text()
    )
    validation = report[f"{family}_directx_translation_status"]["native_validation"]
    job = _workflow_job_section(
        _workflow_texts()["demo-project-testing.yml"],
        f"mlx-{family}-complete-directx-translation",
    )
    assert f"runs-on: {validation['platform']}" in job
    assert "uses: ./.github/actions/install-linux-dxc" in job
    assert validation["test"].split("::")[0] in job
    assert len(_matrix_values(job, "shard_index")) == validation["ci_shard_count"]


def test_every_mlx_checkout_retries_and_verifies_the_pinned_commit():
    """A dropped connection retries; it must not fail a queue group."""
    jobs = yaml.safe_load(_workflow_texts()["demo-project-testing.yml"])["jobs"]
    found = {}
    for name, job in jobs.items():
        for step in job.get("steps", []):
            run = step.get("run", "")
            assert "ml-explore/mlx.git" not in run, (name, step.get("name"))
            assert not re.search(r"git -C mlx[\w-]*", run), (name, step.get("name"))
            for directory, commit, sparse in upstream_fetches(run):
                variable = commit.removeprefix("$")
                assert variable in job["env"], (name, commit)
                assert re.fullmatch(r"[0-9a-f]{40}", job["env"][variable])
                assert all(not path.startswith("/") for path in sparse)
                found.setdefault(name, []).append(directory)
            if "fetch_upstream" in run:
                assert run.count("fetch_upstream") == len(upstream_fetches(run))
    assert {
        "mlx-smoke",
        "mlx-metal-porting",
        "portable-host",
        "directx",
        "opengl",
        "metal",
        "mlx-current-native-parity",
    } <= set(found)


def test_mlx_gather_checkout_preserves_pinned_source_bytes():
    workflow = (WORKFLOW_DIR / "demo-project-testing.yml").read_text(encoding="utf-8")
    for target in ("metal", "metal-float", "directx", "opengl"):
        job = _workflow_job_section(workflow, target)
        step = workflow_text.workflow_step_section(job, "Checkout pinned upstream MLX")
        assert upstream_fetches(step) == [("mlx-upstream", "$MLX_COMMIT", ())]


def test_mlx_float_atomic_reference_uses_fixed_metal_toolchain():
    workflow = (WORKFLOW_DIR / "demo-project-testing.yml").read_text(encoding="utf-8")
    job = _workflow_job_section(workflow, "metal-float")
    assert "runs-on: xcode-27" in job
    assert "DEVELOPER_DIR: /Applications/Xcode_27.1.app/Contents/Developer" in job
    assert "xcodebuild -version | tee .mlx-float-metal/xcode-version.txt" in job
    assert "metal --version | tee .mlx-float-metal/metal-version.txt" in job
    assert "if-no-files-found: error" in job
    assert "include-hidden-files: true" in job
    assert "if: always()" in job
    assert "continue-on-error" not in job
    previous = _workflow_job_section(workflow, "metal")
    assert "runs-on: macos-26" in previous
    assert 'CROSTL_REQUIRE_FLOAT_ATOMIC_MEMORY: "1"' in previous


def test_mlx_project_porting_workflow_runs_tracked_porting_harness():
    workflows = _workflow_texts()
    mlx_porting = workflows.get("demo-project-testing.yml", "")
    frontier = _frontier_accounting_script(mlx_porting)
    harness = (ROOT / "demos" / "integrations" / "mlx" / "run_porting.py").read_text(
        encoding="utf-8"
    )
    mlx_reference_commit = "4367c73b60541ddd5a266ce4644fd93d20223b6e"
    mlx_corpus_commit = "846d176227a0ac13d2667e58d2bb68b322109ab0"
    mlx_current_tree_commit = "9c3d35571ac450a8ecf5c17b4d0e3fac52c08bc8"

    assert mlx_porting, "demo-project-testing.yml must exist"
    for event_name in ("push", "pull_request"):
        trigger_paths = set(_workflow_event_paths(mlx_porting, event_name))
        for path in (
            "tools/run_bounded_command.py",
            "tests/test_run_bounded_command.py",
            "tools/run_directx_diagnostics.py",
            "tests/test_run_directx_diagnostics.py",
            "tests/test_translator/test_directx_reduction_primitives.py",
        ):
            assert any(fnmatchcase(path, pattern) for pattern in trigger_paths), path
    assert "demos/integrations/mlx/run_porting.py" in mlx_porting
    assert f'MLX_COMMIT: "{mlx_reference_commit}"' in mlx_porting
    assert f'MLX_CORPUS_COMMIT: "{mlx_corpus_commit}"' in mlx_porting
    assert f'MLX_CURRENT_TREE_COMMIT: "{mlx_current_tree_commit}"' in mlx_porting
    assert fetches(mlx_porting, "$MLX_COMMIT", "mlx-upstream")
    assert fetches(mlx_porting, "$MLX_CORPUS_COMMIT", "mlx-upstream")
    current_runtime_checkout = workflow_text.workflow_step_section(
        mlx_porting,
        "Checkout current MLX runtime proof corpus",
    )
    assert upstream_fetches(current_runtime_checkout) == [
        ("mlx-current-upstream", "$MLX_CORPUS_COMMIT", KERNEL_TREE)
    ]
    current_tree_checkout = workflow_text.workflow_step_section(
        mlx_porting,
        "Checkout current MLX kernel tree",
    )
    assert upstream_fetches(current_tree_checkout) == [
        (
            "mlx-current-tree-upstream",
            "$MLX_CURRENT_TREE_COMMIT",
            (*KERNEL_TREE, "python/tests", "tests"),
        )
    ]
    current_census = workflow_text.workflow_step_section(
        mlx_porting,
        "Audit current MLX kernel census",
    )
    assert "if: runner.os == 'Linux'" in current_census
    assert '--expected-commit "$MLX_CURRENT_TREE_COMMIT"' in current_census
    assert "--expected-unit-count 49" in current_census
    assert "--expected-entry-count 17832" in current_census
    math_checks = workflow_text.workflow_step_section(
        mlx_porting, "Validate Direct3D Metal math semantics"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_directx_metal_math.py"
    )
    assert "if: runner.os == 'Windows'" in math_checks
    assert 'CROSTL_REQUIRE_DIRECTX_METAL_MATH: "1"' in math_checks
    assert "--timeout-seconds 120 --" in math_checks
    assert "test_directx_metal_math.py::test_directx_metal_math_executes" in math_checks
    assert "mkdir -p directx-math-results" in math_checks
    math_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload Direct3D Metal math evidence"
    )
    assert "if: always() && runner.os == 'Windows'" in math_upload
    assert "path: directx-math-results" in math_upload
    assert "if-no-files-found: error" in math_upload
    atan2_checks = workflow_text.workflow_step_section(
        mlx_porting, "Validate atan2 signed-zero semantics"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_directx_atan2.py"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/fixtures/runtime_verification/metal_uint32_buffers.swift"
    )
    assert "if: runner.os == 'Windows' || runner.os == 'macOS'" in atan2_checks
    assert (
        "CROSTL_REQUIRE_DIRECTX_ATAN2: ${{ runner.os == 'Windows' && '1' || '0' }}"
        in atan2_checks
    )
    assert (
        "CROSTL_REQUIRE_METAL_ATAN2: ${{ runner.os == 'macOS' && '1' || '0' }}"
        in atan2_checks
    )
    assert "--timeout-seconds 120 --" in atan2_checks
    assert "pytest -q -n auto" in atan2_checks
    assert "tests/test_translator/test_directx_atan2.py" in atan2_checks
    atan2_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload atan2 signed-zero evidence"
    )
    assert (
        "if: always() && (runner.os == 'Windows' || runner.os == 'macOS')"
        in atan2_upload
    )
    assert "path: atan2-results" in atan2_upload
    assert "if-no-files-found: error" in atan2_upload
    opengl_math_checks = workflow_text.workflow_step_section(
        mlx_porting, "Validate OpenGL Metal math semantics"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_opengl_metal_math.py"
    )
    assert "if: runner.os == 'Linux'" in opengl_math_checks
    assert 'CROSTL_REQUIRE_OPENGL_METAL_MATH: "1"' in opengl_math_checks
    assert "--timeout-seconds 120 --" in opengl_math_checks
    assert "pytest -q -n auto" in opengl_math_checks
    assert "tests/test_translator/test_opengl_metal_math.py" in opengl_math_checks
    opengl_math_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload OpenGL Metal math evidence"
    )
    assert "if: always() && runner.os == 'Linux'" in opengl_math_upload
    assert "path: opengl-math-results" in opengl_math_upload
    assert "if-no-files-found: error" in opengl_math_upload
    metal_package = workflow_text.workflow_step_section(
        mlx_porting, "Validate native Metal package execution"
    )
    assert 'CROSTL_REQUIRE_METAL_PACKAGE_RUNTIME: "1"' in metal_package
    assert 'CROSTL_REQUIRE_METAL_HELPER_LINKAGE: "1"' in metal_package
    assert "tests/test_translator/test_metal_helper_linkage.py" in metal_package
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_metal_helper_linkage.py"
    )
    assert "if: runner.os == 'macOS'" in metal_package
    assert "--timeout-seconds 300 --" in metal_package
    assert "pytest -q -n auto" in metal_package
    assert "tests/test_translator/test_metal_native_runtime.py" in metal_package
    assert "tests/test_translator/test_exact_thread_grid_runtime.py" in metal_package
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_exact_thread_grid_runtime.py"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_metal_native_runtime.py"
    )
    metal_package_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload native Metal package evidence"
    )
    assert "if: always() && runner.os == 'macOS'" in metal_package_upload
    assert "path: metal-package-results" in metal_package_upload
    assert "if-no-files-found: error" in metal_package_upload
    ownership = workflow_text.workflow_step_section(
        mlx_porting, "Validate Metal builtin ownership"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_metal_builtin_ownership.py"
    )
    assert 'CROSTL_REQUIRE_METAL_BUILTIN_OWNERSHIP: "1"' in ownership
    assert "--timeout-seconds 360 --" in ownership
    assert "pytest -q -n auto" in ownership
    assert "if: runner.os" not in ownership
    ownership_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload Metal builtin ownership evidence"
    )
    assert "if: always()" in ownership_upload
    assert "name: metal-builtin-ownership-${{ runner.os }}" in ownership_upload
    assert "if-no-files-found: error" in ownership_upload
    struct_checks = workflow_text.workflow_step_section(
        mlx_porting, "Prove current MLX complex-power native dispatch"
    )
    assert 'CROSTL_REQUIRE_MLX_CURRENT_COMPLEX_POWER: "1"' in struct_checks
    assert 'CROSTL_REQUIRE_STRUCT_BUFFER_RUNTIME: "1"' in struct_checks
    assert "--timeout-seconds 900 --" in struct_checks
    assert "pytest -q -n auto" in struct_checks
    assert "if: runner.os" not in struct_checks
    for filename in (
        "tests/test_translator/test_struct_buffer_layouts.py",
        "tests/test_translator/test_buffer_requirements.py",
        "demos/integrations/mlx/tests/kernels/test_current_complex_power.py",
    ):
        _assert_workflow_triggers(mlx_porting, filename)
        assert filename in struct_checks
    struct_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload current MLX complex-power evidence"
    )
    assert "if: always()" in struct_upload
    assert "name: mlx-complex-power-${{ runner.os }}" in struct_upload
    assert "if-no-files-found: error" in struct_upload
    binary_shapes = workflow_text.workflow_step_section(
        mlx_porting, "Prove current MLX binary shape parity"
    )
    assert 'CROSTL_REQUIRE_MLX_CURRENT_BINARY_SHAPES: "1"' in binary_shapes
    assert "--timeout-seconds 900 --" in binary_shapes
    assert "pytest -q -n auto" in binary_shapes
    assert "if: runner.os" not in binary_shapes
    assert (
        "demos/integrations/mlx/tests/kernels/test_current_binary_shapes.py"
        in binary_shapes
    )
    _assert_workflow_triggers(
        mlx_porting,
        "demos/integrations/mlx/tests/kernels/test_current_binary_shapes.py",
    )
    binary_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload current MLX binary shape evidence"
    )
    assert "if: always()" in binary_upload
    assert "name: mlx-binary-shapes-${{ runner.os }}" in binary_upload
    assert "mlx-current-tree-upstream/.current-binary-shapes-*" in binary_upload
    assert "include-hidden-files: true" in binary_upload
    assert "if-no-files-found: error" in binary_upload
    primitive_checks = workflow_text.workflow_step_section(
        mlx_porting, "Validate Direct3D reduction primitives"
    )
    assert "if: runner.os == 'Windows'" in primitive_checks
    assert 'CROSTL_REQUIRE_DIRECTX_REDUCTION_PRIMITIVES: "1"' in primitive_checks
    assert (
        "for case in metadata division shuffle combined pair-reduction "
        "special-values two-phase private-array; do" in primitive_checks
    )
    assert "--timeout-seconds 120 --" in primitive_checks
    assert "test_directx_reduction_primitives_execute[$case]" in primitive_checks
    assert "|| failed=1" in primitive_checks
    assert 'exit "$failed"' in primitive_checks
    primitive_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload Direct3D reduction primitive diagnostics"
    )
    assert "if: always() && runner.os == 'Windows'" in primitive_upload
    assert "name: directx-reduction-primitives" in primitive_upload
    assert "path: mlx-current-results" in primitive_upload
    assert mlx_porting.index(
        "Upload Direct3D reduction primitive diagnostics"
    ) < mlx_porting.index("Prove current MLX arg-reduce native validation")
    assert mlx_porting.index(
        "Validate Direct3D reduction primitives"
    ) < mlx_porting.index("Prove current MLX arg-reduce native validation")
    current_arg_reduce = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove current MLX arg-reduce native validation",
    )
    assert (
        "CROSTL_MLX_CURRENT_ROOT: "
        "${{ github.workspace }}/mlx-current-tree-upstream" in current_arg_reduce
    )
    assert 'CROSTL_REQUIRE_MLX_CURRENT_ARG_REDUCE: "1"' in current_arg_reduce
    assert 'CROSTL_REQUIRE_MLX_CURRENT_ARG_REDUCE_RUNTIME: "1"' in current_arg_reduce
    assert "Linux) export CROSTL_MLX_CURRENT_TARGET=opengl" in current_arg_reduce
    assert "Windows) export CROSTL_MLX_CURRENT_TARGET=directx" in current_arg_reduce
    assert "macOS) export CROSTL_MLX_CURRENT_TARGET=metal" in current_arg_reduce
    assert 'PYTEST_XDIST_AUTO_NUM_WORKERS: "2"' in current_arg_reduce
    assert "--basetemp=mlx-current-results/arg-reduce \\" in current_arg_reduce
    assert "--junitxml=mlx-current-results/arg-reduce.xml \\" in current_arg_reduce
    assert (
        "--basetemp=mlx-current-results/arg-reduce-contracts \\" in current_arg_reduce
    )
    assert (
        "--junitxml=mlx-current-results/arg-reduce-contracts.xml \\"
        in current_arg_reduce
    )
    _assert_workflow_triggers(
        mlx_porting, "demos/integrations/mlx/tests/kernels/test_current_arg_reduce.py"
    )
    assert '--expected-commit "$MLX_COMMIT"' in mlx_porting
    assert "--expected-unit-count 40" in mlx_porting
    assert "--expected-entry-count 16446" in mlx_porting
    assert "Enumerate current MLX Metal entry points" in mlx_porting
    assert _matrix_values(mlx_porting, "os") == RUNNER_OSES
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "timeout-minutes: 360" in matrix_job
    assert 'if [[ "$RUNNER_OS" == Windows ]]' in current_arg_reduce
    assert 'export PYTEST_ADDOPTS="-n auto"' not in current_arg_reduce
    assert "python -m pytest -q -n auto \\" in current_arg_reduce
    assert (
        "demos/integrations/mlx/tests/kernels/test_current_arg_reduce.py \\"
        in current_arg_reduce
    )
    from demos.integrations.mlx.tests.kernels.test_current_arg_reduce import (
        RUNTIME_ENTRIES_BY_TARGET,
    )

    runtime_entries = re.search(r"runtime_entries=\((.*?)\)", current_arg_reduce, re.S)
    assert runtime_entries is not None
    assert shlex.split(runtime_entries.group(1)) == RUNTIME_ENTRIES_BY_TARGET["directx"]
    assert (
        """runtime_filter=$(printf ' or %s' "${runtime_entries[@]}")"""
        in current_arg_reduce
    )
    assert '-k "not (${runtime_filter# or })"' in current_arg_reduce
    assert 'PYTHONUNBUFFERED: "1"' in current_arg_reduce
    assert 'for entry in "${runtime_entries[@]}"; do' in current_arg_reduce
    assert "python tools/run_bounded_command.py \\" in current_arg_reduce
    assert '--label "current MLX $entry WARP runtime" \\' in current_arg_reduce
    assert "--timeout-seconds 900 \\" in current_arg_reduce
    assert "python tools/run_directx_diagnostics.py \\" in current_arg_reduce
    assert '--output "mlx-current-results/$entry-directx.jsonl"' in current_arg_reduce
    assert "--module pytest -- \\" in current_arg_reduce
    assert "-vv -s --tb=long -o faulthandler_timeout=120 \\" in current_arg_reduce
    assert '--basetemp="mlx-current-results/$entry"' in current_arg_reduce
    assert current_arg_reduce.index(
        "mkdir -p mlx-current-results"
    ) < current_arg_reduce.index('--basetemp="mlx-current-results/$entry"')
    assert '--junitxml="mlx-current-results/$entry.xml"' in current_arg_reduce
    runtime_upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload current MLX runtime diagnostics"
    )
    assert "if: always()\n" in runtime_upload
    assert "runner.os" not in runtime_upload
    assert "path: mlx-current-results" in runtime_upload
    assert "uses: ./demos/integrations/mlx/actions/upload-evidence\n" in runtime_upload
    assert '-k "$entry"' in current_arg_reduce
    assert '-k "argmin_float32 or argmax_float32"' not in current_arg_reduce
    assert "timeout-minutes: 60" in mlx_porting
    assert re.search(r"\bschedule\s*:", mlx_porting)
    assert 'cron: "31 4 * * *"' in mlx_porting
    assert job_condition("mlx-metal-porting") in mlx_porting
    assert "--mode reduced-frontier" in mlx_porting
    assert "--require-metal-toolchain" in mlx_porting
    assert "Install macOS Metal Toolchain" in mlx_porting
    assert "if: runner.os == 'macOS'" in mlx_porting
    assert "python tools/ensure_metal_toolchain.py" in mlx_porting
    for metal_job_name in (
        "mlx-metal-porting",
        "mlx-unary-metal-roundtrip",
        "mlx-binary-complete-metal-roundtrip",
        "mlx-copy-complete-metal-roundtrip",
        "mlx-reduce-complete-metal-roundtrip",
        "mlx-quantized-complete-metal-roundtrip",
    ):
        metal_job = _workflow_job_section(mlx_porting, metal_job_name)
        assert "xcrun --sdk macosx metal --version" in metal_job
    assert "--require-directx-toolchain" in mlx_porting
    assert "--require-directx-gemv-compiler-frontier" in mlx_porting
    assert "--require-opengl-frontier-toolchain" in mlx_porting
    assert "--require-opengl-gemv-toolchain" in mlx_porting
    assert "--require-opengl-gemv-frontier" not in mlx_porting
    assert "--require-vulkan-gemv-toolchain" in mlx_porting
    assert "--require-vulkan-native-runtime" in mlx_porting
    assert "--require-opengl-native-runtime" in mlx_porting
    assert "Install Windows DirectX Shader Compiler" in mlx_porting
    assert "DirectXShaderCompiler/releases/download/v1.9.2602.24" in mlx_porting
    assert "dxc --version" in mlx_porting
    assert "glslang-tools" in mlx_porting
    assert "glslangValidator --version" in mlx_porting
    assert "moderngl==5.12.0" in mlx_porting
    assert "libegl1" in mlx_porting
    assert "libgl1" in mlx_porting
    assert "libgl1-mesa-dri" in mlx_porting
    assert "libopengl0" in mlx_porting
    assert "Validate OpenGL lowering contracts" in mlx_porting
    assert "opengl_lowers_expected_scalar_and_vector_conversions" in mlx_porting
    assert "opengl_preserves_metal_arithmetic_conversion_order" in mlx_porting
    assert "glsl_atomic_thread_fence" in mlx_porting
    assert "translate_project_reports_unrepresentable_atomic_fence_contract" in (
        mlx_porting
    )
    assert (
        "python -m pytest -q -n auto "
        "demos/integrations/mlx/tests/test_dispatch_contract_fixture.py "
        "demos/integrations/mlx/tests/test_logsumexp_dispatch_contract_fixture.py"
        in mlx_porting
    )
    _assert_workflow_triggers(
        mlx_porting, "demos/integrations/mlx/tests/test_porting_harness.py"
    )
    _assert_workflow_triggers(
        mlx_porting,
        "demos/integrations/mlx/tests/test_logsumexp_dispatch_contract_fixture.py",
    )
    _assert_workflow_triggers(
        mlx_porting,
        "demos/integrations/mlx/tests/test_rms_norm_dispatch_contract_fixture.py",
    )
    _assert_workflow_triggers(
        mlx_porting,
        "demos/integrations/mlx/tests/kernels/test_softmax_native_loader.py",
    )
    assert "Prove pinned MLX Softmax Direct3D native-loader execution" in mlx_porting
    assert "CROSTL_REQUIRE_MLX_SOFTMAX_DIRECTX_NATIVE_LOADER" in mlx_porting
    assert (
        "test_pinned_mlx_softmax_executes_through_directx_native_loader" in mlx_porting
    )
    assert "Prove pinned MLX Softmax OpenGL native-loader execution" in mlx_porting
    assert "CROSTL_REQUIRE_MLX_SOFTMAX_OPENGL_TOOLCHAIN" in mlx_porting
    assert "CROSTL_REQUIRE_MLX_SOFTMAX_OPENGL_NATIVE_LOADER" in mlx_porting
    assert (
        "test_pinned_mlx_softmax_executes_through_opengl_native_loader" in mlx_porting
    )
    _assert_workflow_triggers(
        mlx_porting,
        "demos/integrations/mlx/tests/kernels/test_rms_norm_native_loader.py",
    )
    assert "Prove pinned MLX RMSNorm Direct3D native-loader execution" in mlx_porting
    assert "CROSTL_REQUIRE_MLX_RMS_NORM_DIRECTX_NATIVE_LOADER" in mlx_porting
    assert (
        "test_pinned_mlx_rms_norm_executes_through_directx_native_loader" in mlx_porting
    )
    assert "Prove pinned MLX RMSNorm OpenGL native-loader execution" in mlx_porting
    assert "CROSTL_REQUIRE_MLX_RMS_NORM_OPENGL_NATIVE_LOADER" in mlx_porting
    assert (
        "test_pinned_mlx_rms_norm_executes_through_opengl_native_loader" in mlx_porting
    )
    _assert_workflow_triggers(
        mlx_porting,
        "demos/integrations/mlx/tests/kernels/test_layer_norm_native_loader.py",
    )
    _assert_workflow_triggers(
        mlx_porting,
        "demos/integrations/mlx/tests/kernels/test_layer_norm_vjp_native_loader.py",
    )
    assert "Prove pinned MLX LayerNorm Direct3D native-loader execution" in mlx_porting
    assert "CROSTL_REQUIRE_MLX_LAYER_NORM_DIRECTX_NATIVE_LOADER" in mlx_porting
    assert (
        "test_pinned_mlx_layer_norm_executes_through_directx_native_loader"
        in mlx_porting
    )
    assert "Prove pinned MLX LayerNorm OpenGL native-loader execution" in mlx_porting
    assert "CROSTL_REQUIRE_MLX_LAYER_NORM_OPENGL_NATIVE_LOADER" in mlx_porting
    assert (
        "test_pinned_mlx_layer_norm_executes_through_opengl_native_loader"
        in mlx_porting
    )
    _assert_workflow_triggers(
        mlx_porting, "demos/integrations/mlx/tests/test_quantized_directx_proof.py"
    )
    _assert_workflow_triggers(
        mlx_porting, "demos/integrations/mlx/tests/test_quantized_opengl_proof.py"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_codegen/test_SPIRV_codegen.py"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_codegen/test_directx_codegen.py"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_private_pointer_partition_runtime.py"
    )
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_project_translation.py"
    )
    assert "Verify MLX frontier accounting" in mlx_porting
    assert "expected the exact 11-source non-fence MLX frontier" in frontier
    assert 'scope["nonFenceFrontierSources"]' in frontier
    assert "cleanFrontierSources" not in (mlx_porting + frontier)
    assert "MLX summary identity or status is incorrect" in frontier
    assert "MLX summary check names must be unique" in frontier
    assert "MLX checkout proof does not match the pinned revision" in frontier
    assert (
        "fence contract accounting must refuse every fence artifact and emit none"
        in frontier
    )
    assert 'fence["failedArtifactCount"] != MLX_FENCE_FAILED_ARTIFACT_COUNT' in frontier
    assert "MLX_DIRECTX_TOOLCHAIN_FRONTIER_SOURCES" in frontier
    assert "MLX_DIRECTX_TOOLCHAIN_ARTIFACT_COUNT" in frontier
    assert "MLX_DIRECTX_TOOLCHAIN_ENTRY_POINT_COUNTS" in frontier
    assert "MLX_DIRECTX_BFLOAT16_LOWERING_EVIDENCE" in frontier
    assert "MLX_DYNAMIC_WORKGROUP_DISPATCH_EVIDENCE" in frontier
    assert "MLX_DIRECTX_DYNAMIC_WORKGROUP_ENTRY_POINT_COUNTS" in frontier
    assert "MLX_DIRECTX_DYNAMIC_WORKGROUP_FRONTIER_SOURCES" in frontier
    assert "MLX_HOST_DISPATCH_IMPORT_RESOLVED_ISSUE" in frontier
    assert "MLX_LAYER_NORM_DISPATCH_VARIANTS" in frontier
    assert "MLX_LOGSUMEXP_DISPATCH_VARIANTS" in frontier
    assert "MLX_RMS_NORM_DISPATCH_VARIANTS" in frontier
    assert 'checks["directx-frontier"]' in frontier
    assert 'checks["vulkan-frontier"]' in frontier
    assert 'directx["directxToolchainArtifactCount"]' in frontier
    assert 'directx["directxToolchainValidatedArtifactCount"]' in frontier
    assert 'directx["directxToolchainValidatedEntryPointCounts"]' in frontier
    assert 'directx["directxToolchainValidatedEntryPointCount"]' in frontier
    assert 'directx["toolchainRuns"] != directx_entry_point_count' in frontier
    assert "DirectX frontier accounting is incomplete" in frontier
    assert 'directx["bfloat16LoweringEvidence"]' in frontier
    assert "DirectX bfloat16 lowering evidence is incomplete" in frontier
    assert "DirectX workgroup blocker evidence changed" in frontier
    assert "expected no fail-closed DirectX compute entries" in frontier
    assert "LayerNorm dispatch frontier evidence is incomplete" in frontier
    assert "LogSumExp dispatch frontier evidence is incomplete" in frontier
    assert "RMSNorm dispatch frontier evidence is incomplete" in frontier
    assert "matched-materialized-host-names" in frontier
    assert "DirectX frontier toolchain must validate every configured" in frontier
    assert "source artifact and compute entry" in frontier
    assert "Vulkan frontier accounting is incomplete" in frontier
    assert "Vulkan frontier toolchain validation is incomplete" in frontier
    assert 'checks["gemv-directx-compiler-frontier"]' in frontier
    assert "GEMV_DIRECTX_EXPECTED_ENTRY_POINTS" in frontier
    assert "GEMV_WORKGROUP_SIZE_RULE" in frontier
    assert "GEMV_REPORT_WORKGROUP_SIZE_RULE" in frontier
    assert "GEMV_EXPECTED_RESOLVED_WORKGROUP_SIZES" in frontier
    assert 'gemv_directx["entryProfile"] != "cs_6_2"' in frontier
    assert 'gemv_directx["compilerArguments"]' in frontier
    assert 'gemv_directx["minimumShaderModel"] != "6.2"' in frontier
    assert 'run["profile"] != "cs_6_2"' in frontier
    assert 'run["compilerArguments"] != ["-enable-16bit-types"]' in frontier
    assert 'run["minimumShaderModel"] != "6.2"' in frontier
    assert 'gemv_directx["artifactPackaging"]' in frontier
    assert 'gemv_directx["hostNamedMaterializationCount"] != 224' in frontier
    assert 'gemv_directx["reportExecutionEntryCount"] != 224' in frontier
    assert 'gemv_directx["executionIdentityJoinCount"] != 224' in frontier
    assert 'gemv_directx["generatedTargetEntryIdentityCount"] != 224' in frontier
    assert 'gemv_directx["generatedNumthreadsContractCount"] != 224' in frontier
    assert 'gemv_directx["bareValueDiscardCount"] != 0' in frontier
    assert 'gemv_directx["entryProfileDiagnosticCount"] != 0' in frontier
    assert 'gemv_directx["entryProfileUnusedValueWarningCount"] != 0' in frontier
    assert 'library_run["unusedValueWarningCount"] != 0' in frontier
    assert 'gemv_directx["libraryProfile"] != "lib_6_6"' in frontier
    assert 'library_run["profile"] != "lib_6_6"' in frontier
    assert 'library_run["compilerArguments"]' in frontier
    assert 'library_run["minimumShaderModel"] != "6.2"' in frontier
    assert 'gemv_directx["libraryExportCount"] != 224' in frontier
    assert 'gemv_directx["compilerCoveredEntryPointCount"] != 224' in frontier
    assert "DirectX GEMV resolved workgroup-size evidence is incomplete" in (frontier)
    assert "library-profile-numthreads-ignored" in frontier
    assert "DirectX GEMV compiler warning classification changed" in frontier
    assert "DirectX GEMV compiler warning evidence changed" in frontier
    assert "DirectX GEMV execution non-claims changed" in frontier
    assert "GEMV_OPENGL_WORKGROUP_SIZE_ISSUE" not in (mlx_porting + frontier)
    assert 'gemv_directx["numthreadsContractEstablished"] is not True' in frontier
    assert 'gemv_directx["exactWorkgroupSizeEstablished"] is not True' in frontier
    assert 'checks["gemv-opengl-toolchain"]' in frontier
    assert 'scope["openglGemvToolchainRequired"]' in frontier
    assert 'gemv_opengl["workgroupSizeRuleConfigured"] is not True' in frontier
    assert 'gemv_opengl["runnableArtifactClaimed"] is not False' in frontier
    assert 'gemv_opengl["toolchainValidatedArtifactCount"]' in frontier
    assert 'gemv_opengl["compilerValidatedArtifactClaimed"] is not True' in (frontier)
    assert "OpenGL GEMV toolchain evidence is incomplete" in frontier
    assert 'checks["reference-accessor-lvalue-identity"]' in frontier
    assert "reference accessor proof accounting is incomplete" in frontier
    assert "reference accessor {target} storage evidence is incomplete" in frontier
    assert "reference accessor {target} const-read evidence is incomplete" in frontier
    assert "reference accessor {target} native validation must be" in frontier
    assert "MLX_OPENGL_TOOLCHAIN_FRONTIER_SOURCES" in frontier
    assert "MLX_OPENGL_INDEX_RANGE_ASSERTIONS" in frontier
    assert "MLX_OPENGL_INDEX_RANGE_ASSERTION_EXPRESSIONS" in frontier
    assert "MLX_OPENGL_INDEX_RANGE_ASSERTION_MINIMUM" in frontier
    assert "MLX_OPENGL_INDEX_RANGE_ASSERTION_MAXIMUM" in frontier
    assert "MLX_OPENGL_DYNAMIC_WORKGROUP_FRONTIER_SOURCES" in frontier
    assert "expected 8 OpenGL attempted frontier sources" in frontier
    assert "expected 3 OpenGL toolchain frontier sources" in frontier
    assert "OpenGL target-split frontier accounting is incomplete" in frontier
    assert "OpenGL dynamic-workgroup evidence changed" in frontier
    assert "OpenGL dynamic-workgroup source join is incomplete" in frontier
    assert "MLX_OPENGL_WORKGROUP_BLOCKED_FRONTIER_SOURCES" in frontier
    assert "OpenGL frontier toolchain must validate every emitted source" in (frontier)
    assert 'opengl["indexRangeAssertionEvidence"]' in frontier
    assert "OpenGL index-range portability evidence is incomplete" in frontier
    assert 'opengl["runtimeIntegrationIncluded"] is not False' in frontier
    assert "mlx/backend/metal/kernels/binary_two.metal" in frontier
    assert "mesa-vulkan-drivers" in mlx_porting
    assert "vulkan==1.3.275.1" in mlx_porting
    assert "vulkaninfo --summary" in mlx_porting
    assert "mlx-full-corpus-scout:" in mlx_porting
    assert "MLX full-corpus artifact scout" in mlx_porting
    assert (
        "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
        in mlx_porting
    )
    assert "--mode full-corpus" in mlx_porting
    assert "full-corpus-summary.json" in mlx_porting
    assert "out-full-corpus" in mlx_porting
    assert "name: mlx-full-corpus-scout" in mlx_porting
    assert "include-hidden-files: true" in mlx_porting
    assert "retention-days: 14" in mlx_porting
    assert 'command_name="validate-directx-frontier-toolchain"' in harness
    assert 'command_name="validate-vulkan-frontier-toolchain"' in harness
    assert "require_directx_toolchain" in harness
    assert '"--run-toolchains"' in harness
    assert '"--validate"' in harness
    assert "FULL_CORPUS_EXPECTED_ARTIFACT_COUNT" in harness
    assert "FULL_CORPUS_EXPECTED_TRANSLATED_ARTIFACT_COUNT" in harness
    assert "FULL_CORPUS_EXPECTED_FENCE_FAILURE_COUNT" in harness
    assert "FULL_CORPUS_MAX_TEMPLATE_SPECIALIZATIONS = 4096" in harness
    assert "FULL_CORPUS_MAX_TEMPLATE_MATERIALIZATION_WORK = 131072" in harness
    assert "FULL_CORPUS_TRANSLATION_TIMEOUT_SECONDS = 900" in harness
    assert "blocked-by-tracked-issues" in harness
    assert "without tracked issue references" in harness
    assert "runtime-readiness" in harness
    assert "runtime-test-manifest" in harness
    assert "VulkanComputeRuntime" in harness
    assert "require_vulkan_native_runtime" in harness
    for tracked_issue_number in (
        1312,
        1376,
        1388,
        1392,
        1394,
        1471,
    ):
        assert f"https://github.com/CrossGL/crosstl/issues/{tracked_issue_number}" in (
            harness
        )
    for resolved_issue_number in (
        1661,
        1184,
        1203,
        1204,
        1206,
        1205,
        1207,
        1218,
        1222,
        1238,
        1239,
        1240,
        1246,
        1248,
        1249,
        1250,
        1259,
        1260,
        1261,
        1274,
        1287,
        1329,
        1338,
        1340,
        1346,
        1355,
        1354,
        1362,
        1396,
        1452,
        1453,
        1454,
        1300,
        1317,
    ):
        assert (
            f"https://github.com/CrossGL/crosstl/issues/{resolved_issue_number}"
            not in mlx_porting
        )
        assert (
            f"https://github.com/CrossGL/crosstl/issues/{resolved_issue_number}"
            in harness
        )
    for tracked_issue_number in (1317,):
        assert (
            f"https://github.com/CrossGL/crosstl/issues/{tracked_issue_number}"
            not in mlx_porting
        )
        assert (
            f"https://github.com/CrossGL/crosstl/issues/{tracked_issue_number}"
            in harness
        )
    assert "MLX_DIRECTX_VULKAN_FRONTIER_SOURCES" in harness
    assert "MLX_DIRECTX_TOOLCHAIN_FRONTIER_SOURCES" in harness
    assert "MLX_DIRECTX_TOOLCHAIN_ENTRY_POINT_COUNTS" in harness
    assert "MLX_DIRECTX_TOOLCHAIN_ENTRY_POINT_COUNT" in harness
    assert "MLX_DYNAMIC_WORKGROUP_FRONTIER_SOURCES" in harness
    assert "MLX_DYNAMIC_WORKGROUP_DIAGNOSTIC_CODE" in harness
    assert "MLX_DYNAMIC_WORKGROUP_DISPATCH_EVIDENCE" in harness
    assert '"specializationCount": 39' in harness
    assert '"sourceEntryPointIdentityStatus"' in harness
    assert "MLX_BLOCKED_REDUCED_FRONTIER_SOURCES" in harness
    assert "_check_atomic_fence_contract" in harness
    assert "project.translate.directx-atomic-fence-unsupported" in harness
    assert "project.translate.opengl-atomic-fence-unsupported" in harness
    assert "project.translate.vulkan-atomic-fence-unsupported" in harness
    assert "directx.atomic-thread-fence-contract-lowering" in harness
    assert "opengl.atomic-thread-fence-contract-lowering" in harness
    assert "spirv.atomic-thread-fence-contract-lowering" in harness
    assert "mlx/backend/metal/kernels/binary_two.metal" in harness
    assert "mlx/backend/metal/kernels/fence.metal" in harness
    assert "mlx/backend/metal/kernels/random.metal" in harness
    assert "mlx/backend/metal/kernels/ternary.metal" in harness
    assert "arange-opengl" in harness
    assert "metalIncludesFiltered" in harness


def test_mlx_platform_runtime_workflow_preserves_pinned_checkout():
    workflow = _workflow_texts().get("demo-project-testing.yml", "")
    mlx_commit = "4367c73b60541ddd5a266ce4644fd93d20223b6e"

    assert workflow, "demo-project-testing.yml must exist"
    assert f'MLX_COMMIT: "{mlx_commit}"' in workflow
    assert any(
        fnmatchcase("tests/test_ci_workflows.py", pattern)
        for pattern in _workflow_event_paths(workflow, "pull_request")
    )
    assert '"tests/test_tools/test_ci_workflows.py"' not in workflow
    workflow = "\n".join(
        _workflow_job_section(workflow, name)
        for name in ("directx-dispatch-sequence", "opengl-dispatch-sequence")
    )
    assert (
        upstream_fetches(workflow) == [("mlx-upstream", "$MLX_COMMIT", KERNEL_TREE)] * 2
    )
    assert workflow.count("CROSTL_MLX_SOURCE_ROOT: mlx-upstream") == 2
    assert "continue-on-error" not in workflow


def test_mlx_frontier_accounting_workflow_imports_available_harness_symbols():
    script = _frontier_accounting_script(_workflow_texts()["demo-project-testing.yml"])
    tree = ast.parse(script)
    harness_import = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "demos.integrations.mlx.run_porting"
    )
    harness = __import__(
        "demos.integrations.mlx.run_porting",
        fromlist=["run_porting"],
    )

    missing = sorted(
        alias.name for alias in harness_import.names if not hasattr(harness, alias.name)
    )
    assert missing == []


def test_mlx_frontier_accounting_counts_refused_vulkan_sources_separately():
    """Refused Vulkan frontier sources are verified by run_porting, not counted as translated."""
    from demos.integrations.mlx import run_porting

    script = _frontier_accounting_script(_workflow_texts()["demo-project-testing.yml"])
    assert set(run_porting.MLX_VULKAN_FRONTIER_SOURCES) == set(
        run_porting.MLX_DIRECTX_VULKAN_FRONTIER_SOURCES
    ) - set(run_porting.MLX_VULKAN_FRONTIER_REFUSALS) - set(
        run_porting.MLX_VULKAN_DYNAMIC_WORKGROUP_FRONTIER_SOURCES
    )
    assert "vulkan_translated_sources = set(MLX_VULKAN_FRONTIER_SOURCES)" in script
    for translated in (
        'set(scope["vulkanTranslatedFrontierSources"])',
        'set(vulkan["sources"])',
        'vulkan["unitCount"]',
        'vulkan["artifactCount"]',
        'vulkan["toolchainRuns"]',
    ):
        comparison = script[script.index(translated) :].split("\n", 2)
        assert "vulkan_translated_sources" in "".join(comparison[:2]), translated


def test_mlx_platform_runtime_wires_directx_graph_device_proof():
    workflow = _workflow_texts().get("demo-project-testing.yml", "")
    directx = _workflow_job_section(workflow, "directx-dispatch-sequence")
    node_id = (
        "tests/test_translator/test_runtime_graph_device.py::"
        "test_directx_dispatch_sequence_executes_shared_temporary_on_device"
    )

    assert "runs-on: windows-latest" in directx
    assert "Install DirectX Shader Compiler" in directx
    assert "Get-FileHash -Path $archive -Algorithm SHA256" in directx
    assert "cf658aacf070d3045e31b8f1f8a696c2945f37c1095019481ef7c513368db3b4" in (
        directx
    )
    assert 'python -m pip install -e ".[directx-runtime]" pytest-xdist' in directx
    assert 'CROSTL_RUN_DIRECTX_DISPATCH_SEQUENCE_DEVICE_TEST: "1"' in directx
    assert node_id in directx
    assert "python -m pytest -q -n auto" in directx
    assert "-k" not in directx


def test_mlx_platform_runtime_wires_opengl_graph_device_proof():
    workflow = _workflow_texts().get("demo-project-testing.yml", "")
    opengl = _workflow_job_section(workflow, "opengl-dispatch-sequence")
    node_id = (
        "tests/test_translator/test_runtime_graph_device.py::"
        "test_opengl_dispatch_sequence_executes_shared_temporary_on_device"
    )

    assert "runs-on: ubuntu-latest" in opengl
    assert "moderngl==5.12.0" in opengl
    assert "glslangValidator --version" in opengl
    assert 'CROSTL_RUN_OPENGL_DISPATCH_SEQUENCE_DEVICE_TEST: "1"' in opengl
    assert "EGL_PLATFORM: surfaceless" in opengl
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl
    assert "PYOPENGL_PLATFORM: egl" in opengl
    assert node_id in opengl
    assert "python -m pytest -q -n auto" in opengl
    assert "-k" not in opengl


def test_mlx_project_porting_workflow_runs_quantized_directx_proof_on_windows():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")

    assert "name: Prove pinned MLX quantized DirectX lowering" in mlx_porting
    assert "name: Prove pinned MLX quantized gather DirectX lowering" in mlx_porting
    assert "if: runner.os == 'Windows'" in mlx_porting
    assert "python demos/integrations/mlx/prove_quantized_directx.py" in mlx_porting
    assert "--work-dir .crosstl-mlx-porting/quantized-directx" in mlx_porting
    assert "--work-dir .crosstl-mlx-porting/quantized-gather-directx" in mlx_porting
    assert "--entry-point affine_gather_qmv_fast_float_gs_32_b_2" in mlx_porting
    assert "--require-directx-toolchain" in mlx_porting


def test_mlx_project_porting_workflow_runs_quantized_opengl_proof_on_linux():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")

    assert "name: Prove pinned MLX quantized OpenGL lowering" in mlx_porting
    assert "name: Prove pinned MLX quantized gather OpenGL lowering" in mlx_porting
    assert "if: runner.os == 'Linux'" in mlx_porting
    assert "python demos/integrations/mlx/prove_quantized_opengl.py" in mlx_porting
    assert "--work-dir .crosstl-mlx-porting/quantized-opengl" in mlx_porting
    assert "--work-dir .crosstl-mlx-porting/quantized-gather-opengl" in mlx_porting
    assert "--entry-point affine_gather_qmv_fast_float_gs_32_b_2" in mlx_porting
    assert "--require-opengl-toolchain" in mlx_porting


def test_mlx_project_porting_workflow_runs_backend_runtime_contracts():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")

    for name, environment, test_name in (
        (
            "Validate Direct3D wave shuffle runtime contract",
            "CROSTL_RUN_DIRECTX_BOUNDED_WAVE_SHUFFLE_DEVICE_TEST",
            "directx_compute_runtime_executes_bounded_wave_shuffle_and_fill_up_on_device",
        ),
        (
            "Validate Direct3D copysign runtime contract",
            "CROSTL_RUN_DIRECTX_COPYSIGN_DEVICE_TEST",
            "directx_compute_runtime_executes_copysign_bit_patterns_on_device",
        ),
        (
            "Validate Direct3D inverse-hyperbolic runtime contract",
            "CROSTL_RUN_DIRECTX_INVERSE_HYPERBOLIC_DEVICE_TEST",
            "directx_compute_runtime_executes_inverse_hyperbolic_numerics_on_device",
        ),
    ):
        step = workflow_text.workflow_step_section(mlx_porting, name)
        assert "if: runner.os == 'Windows'" in step
        assert f'{environment}: "1"' in step
        assert test_name in step
        assert "-n auto" in step
        assert "mlx-upstream" not in step

    directx_private_pointer_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove Direct3D local-struct byte-view native readback",
    )
    assert "if: runner.os == 'Windows'" in directx_private_pointer_step
    assert (
        "CROSTL_REQUIRE_PRIVATE_POINTER_RUNTIME: directx"
        in directx_private_pointer_step
    )
    assert (
        "test_private_pointer_native_readback[local-struct-byte-view-directx]"
        in directx_private_pointer_step
    )
    assert "-k" not in directx_private_pointer_step
    assert "-n auto" in directx_private_pointer_step

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Validate OpenGL copysign runtime contract",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert 'CROSTL_RUN_OPENGL_COPYSIGN_DEVICE_TEST: "1"' in opengl_step
    assert "opengl_compute_runtime_executes_copysign_bit_patterns_on_device" in (
        opengl_step
    )
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert "-n auto" in opengl_step
    assert "mlx-upstream" not in opengl_step

    opengl_private_pointer_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove OpenGL local-struct byte-view native readback",
    )
    assert "if: runner.os == 'Linux'" in opengl_private_pointer_step
    assert (
        "CROSTL_REQUIRE_PRIVATE_POINTER_RUNTIME: opengl" in opengl_private_pointer_step
    )
    assert (
        "test_private_pointer_native_readback[local-struct-byte-view-opengl]"
        in opengl_private_pointer_step
    )
    assert "-k" not in opengl_private_pointer_step
    assert "EGL_PLATFORM: surfaceless" in opengl_private_pointer_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_private_pointer_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_private_pointer_step
    assert "-n auto" in opengl_private_pointer_step

    vulkan_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Validate generated OpenGL subgroup contract through Vulkan",
    )
    assert "if: runner.os == 'Linux'" in vulkan_step
    assert 'CROSTL_RUN_OPENGL_GLSL_VULKAN_DEVICE_TEST: "1"' in vulkan_step
    assert "opengl_glsl_wave_shuffle_executes_via_vulkan_on_device" in vulkan_step
    assert "VK_DRIVER_FILES" in vulkan_step
    assert "VK_ICD_FILENAMES" in vulkan_step
    assert "lvp_icd*.json" in vulkan_step
    assert "vulkaninfo --summary" in vulkan_step
    assert "-n auto" in vulkan_step
    assert "mlx-upstream" not in vulkan_step


def test_mlx_project_porting_workflow_requires_native_artifact_refresh():
    workflow = _workflow_texts().get("demo-project-testing.yml", "")
    step = workflow_text.workflow_step_section(
        workflow, "Prove native artifact contract refresh"
    )
    assert 'CROSTL_REQUIRE_ARTIFACT_REFRESH_COMPILER: "1"' in step
    assert "tests/test_artifact_contract_refresh.py" in step
    assert "tests/test_artifact_contract_refresh.py::" not in step
    assert "-n auto" in step
    assert "if:" not in step
    assert "continue-on-error" not in step
    assert "--basetemp build/reports/artifact-refresh-native" in step
    assert "--junitxml build/reports/artifact-refresh-native.xml" in step
    assert workflow.index("Install Linux SPIR-V tools") < workflow.index(
        "Prove native artifact contract refresh"
    )
    assert workflow.index("Install Windows DirectX Shader Compiler") < workflow.index(
        "Prove native artifact contract refresh"
    )
    assert workflow.index("Install macOS Metal Toolchain") < workflow.index(
        "Prove native artifact contract refresh"
    )
    for path in (
        "tools/refresh_artifact_contract.py",
        "tests/test_artifact_contract_refresh.py",
    ):
        _assert_workflow_triggers(workflow, path)
    upload = workflow_text.workflow_step_section(
        workflow, "Upload native artifact refresh evidence"
    )
    assert "if: always()" in upload
    assert "artifact-refresh-native-${{ runner.os }}" in upload
    assert "build/reports/artifact-refresh-native" in upload


def test_mlx_project_porting_workflow_runs_native_loader_dispatch_bridge():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    integration_test = (
        "tests/test_translator/test_native_loader_dispatch_integration.py"
    )
    limits_step = workflow_text.workflow_step_section(
        mlx_porting, "Validate native dispatch limits"
    )
    assert "tests/test_translator/test_native_dispatch_limits.py" in limits_step
    assert "-n auto" in limits_step
    assert "if:" not in limits_step

    _assert_workflow_triggers(mlx_porting, integration_test)
    _assert_workflow_triggers(
        mlx_porting, "tests/test_translator/test_native_dispatch_limits.py"
    )

    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove native loader Direct3D dispatch bridge",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert 'CROSTL_RUN_NATIVE_LOADER_DIRECTX_DEVICE_TEST: "1"' in directx_step
    assert (
        f"{integration_test}::"
        "test_native_loader_descriptor_executes_directx_on_device" in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert "mlx-upstream" not in directx_step
    assert f"{integration_test}::test_native_directx_workgroup_limits" in directx_step

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove native loader OpenGL dispatch bridge",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert 'CROSTL_RUN_NATIVE_LOADER_OPENGL_DEVICE_TEST: "1"' in opengl_step
    assert (
        f"{integration_test}::"
        "test_native_loader_descriptor_executes_opengl_on_device" in opengl_step
    )
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert "mlx-upstream" not in opengl_step
    assert f"{integration_test}::test_native_opengl_workgroup_limits" in opengl_step
    assert (
        f"{integration_test}::test_native_opengl_submission_error_is_not_success"
        in opengl_step
    )


def test_mlx_project_porting_workflow_proves_initialized_read_write_execution():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "tests/test_translator/test_initialized_read_write_runtime.py"

    _assert_workflow_triggers(mlx_porting, test_path)

    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove initialized read-write Direct3D native execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert 'CROSTL_RUN_INITIALIZED_READ_WRITE_DIRECTX_DEVICE_TEST: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_directx_initialized_read_write_resource_executes_on_device"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove initialized read-write OpenGL native execution",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert 'CROSTL_RUN_INITIALIZED_READ_WRITE_OPENGL_DEVICE_TEST: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_opengl_initialized_read_write_resource_executes_on_device" in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step


def test_mlx_project_porting_workflow_proves_shared_native_allocation_execution():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "tests/test_translator/test_shared_native_allocations_runtime.py"

    _assert_workflow_triggers(mlx_porting, test_path)

    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove shared allocation Direct3D native execution",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove shared allocation Direct3D native execution",
        "Install Windows DirectX Shader Compiler",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove shared allocation Direct3D native execution",
        "Install Windows Direct3D runtime dependencies",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        'CROSTL_RUN_SHARED_NATIVE_ALLOCATION_DIRECTX_DEVICE_TEST: "1"' in directx_step
    )
    assert (
        f"{test_path}::test_directx_shared_native_allocation_executes_on_device"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert "mlx-upstream" not in directx_step

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove shared allocation OpenGL native execution",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove shared allocation OpenGL native execution",
        "Install Linux SPIR-V tools",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove shared allocation OpenGL native execution",
        "Install Linux runtime dependencies",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert 'CROSTL_RUN_SHARED_NATIVE_ALLOCATION_OPENGL_DEVICE_TEST: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::test_opengl_shared_native_allocation_executes_on_device"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert "mlx-upstream" not in opengl_step


def test_mlx_project_porting_workflow_runs_pinned_arange_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_arange_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX arange OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in step
    assert "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in step
    assert 'CROSTL_REQUIRE_MLX_ARANGE_OPENGL_NATIVE_LOADER: "1"' in step
    assert "EGL_PLATFORM: surfaceless" in step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in step
    assert "PYOPENGL_PLATFORM: egl" in step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_arange_executes_through_opengl_native_loader" in step
    )
    assert "-n auto" in step
    assert "-k" not in step

    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX arange Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_ARANGE_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_arange_executes_through_directx_native_loader" in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step


def test_mlx_project_porting_workflow_runs_pinned_binary_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_binary_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX binary add OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_BINARY_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_binary_add_executes_through_opengl_native_loader"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step

    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX binary add Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_BINARY_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_binary_add_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step


def test_mlx_project_porting_workflow_runs_pinned_copy_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_copy_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX copy OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_COPY_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_copy_executes_through_opengl_native_loader" in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step

    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX copy Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_COPY_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_copy_executes_through_directx_native_loader" in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step


def test_mlx_project_porting_workflow_runs_pinned_logsumexp_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_logsumexp_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX LogSumExp Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in step
    assert "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in step
    assert 'CROSTL_REQUIRE_MLX_LOGSUMEXP_DIRECTX_NATIVE_LOADER: "1"' in step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_logsumexp_executes_through_directx_native_loader" in step
    )
    assert "-n auto" in step
    assert "-k" not in step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LogSumExp Direct3D native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )
    assert mlx_porting.index(
        "- name: Prove pinned MLX LogSumExp Direct3D native-loader execution"
    ) < mlx_porting.index("- name: Run MLX project-porting checks")

    runtime_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX LogSumExp OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in runtime_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in runtime_step
    )
    assert 'CROSTL_REQUIRE_MLX_LOGSUMEXP_OPENGL_NATIVE_LOADER: "1"' in runtime_step
    assert "EGL_PLATFORM: surfaceless" in runtime_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in runtime_step
    assert "PYOPENGL_PLATFORM: egl" in runtime_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_logsumexp_executes_through_opengl_native_loader"
        in runtime_step
    )
    assert "-n auto" in runtime_step
    assert "-k" not in runtime_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LogSumExp OpenGL native-loader execution",
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LogSumExp OpenGL native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Validate pinned MLX LogSumExp OpenGL dispatch artifacts",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_LOGSUMEXP_OPENGL_TOOLCHAIN: "1"' in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_logsumexp_translates_to_guarded_opengl_artifacts"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Validate pinned MLX LogSumExp OpenGL dispatch artifacts",
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_pinned_rms_norm_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_rms_norm_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX RMSNorm Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_RMS_NORM_DIRECTX_NATIVE_LOADER: "1"' in (directx_step)
    assert (
        f"{test_path}::"
        "test_pinned_mlx_rms_norm_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX RMSNorm Direct3D native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX RMSNorm OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_RMS_NORM_OPENGL_NATIVE_LOADER: "1"' in (opengl_step)
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_rms_norm_executes_through_opengl_native_loader" in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX RMSNorm OpenGL native-loader execution",
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX RMSNorm OpenGL native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_pinned_rms_norm_vjp_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = (
        "demos/integrations/mlx/tests/kernels/test_rms_norm_vjp_native_loader.py"
    )

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX RMSNorm VJP Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_RMS_NORM_VJP_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_rms_norm_vjp_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX RMSNorm VJP Direct3D native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX RMSNorm VJP OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_RMS_NORM_VJP_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_rms_norm_vjp_executes_through_opengl_native_loader"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX RMSNorm VJP OpenGL native-loader execution",
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX RMSNorm VJP OpenGL native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_pinned_layer_norm_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_layer_norm_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX LayerNorm Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_LAYER_NORM_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_layer_norm_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LayerNorm Direct3D native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX LayerNorm OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_LAYER_NORM_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_layer_norm_executes_through_opengl_native_loader"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LayerNorm OpenGL native-loader execution",
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LayerNorm OpenGL native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_pinned_layer_norm_vjp_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = (
        "demos/integrations/mlx/tests/kernels/test_layer_norm_vjp_native_loader.py"
    )

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX LayerNorm VJP Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert (
        'CROSTL_REQUIRE_MLX_LAYER_NORM_VJP_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    )
    assert (
        f"{test_path}::"
        "test_pinned_mlx_layer_norm_vjp_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LayerNorm VJP Direct3D native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX LayerNorm VJP OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_LAYER_NORM_VJP_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_layer_norm_vjp_executes_through_opengl_native_loader"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LayerNorm VJP OpenGL native-loader execution",
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX LayerNorm VJP OpenGL native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_pinned_arg_reduce_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_arg_reduce_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step_name = "Prove pinned MLX arg-reduce Direct3D native-loader execution"
    directx_step = workflow_text.workflow_step_section(mlx_porting, directx_step_name)
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_ARG_REDUCE_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_arg_reduce_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        directx_step_name,
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step_name = "Prove pinned MLX arg-reduce OpenGL native-loader execution"
    opengl_step = workflow_text.workflow_step_section(mlx_porting, opengl_step_name)
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_ARG_REDUCE_OPENGL_TOOLCHAIN: "1"' in opengl_step
    assert 'CROSTL_REQUIRE_MLX_ARG_REDUCE_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "MESA_LOADER_DRIVER_OVERRIDE: llvmpipe" in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_arg_reduce_executes_through_opengl_native_loader"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_pinned_attention_native_loader_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_scaled_dot_product_attention_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step_name = (
        "Prove pinned MLX scaled-attention Direct3D native-loader execution"
    )
    directx_step = workflow_text.workflow_step_section(mlx_porting, directx_step_name)
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_ATTENTION_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_attention_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        directx_step_name,
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step_name = (
        "Prove pinned MLX scaled-attention OpenGL native-loader execution"
    )
    opengl_step = workflow_text.workflow_step_section(mlx_porting, opengl_step_name)
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_ATTENTION_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "MESA_LOADER_DRIVER_OVERRIDE: llvmpipe" in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_attention_executes_through_opengl_native_loader" in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Checkout current MLX runtime proof corpus",
    )


def _assert_dot_runs_on_reference_warp(workflow):
    """The multi-wave dot reduction executes on the WARP conformance reference.

    WARP 1.0.21 returns wrong WaveActiveSum results for partially active waves
    in 512-invocation groups (#2120), which is the dot kernel's final step, and
    WARP 1.0.19 passes the matrix's fixed HLSL controls for that case. The
    script must pin the very libraries the conformance matrix names, and the
    required library must come back even after a failure.
    """

    dot = "Prove pinned MLX dot Direct3D native-loader execution"
    select = workflow_text.workflow_step_section(
        workflow, "Select the reference WARP 1.0.19 for the multi-wave dot"
    )
    assert "id: dot-warp" in select
    assert "if: runner.os == 'Windows'" in select
    assert "shell: pwsh" in select
    assert f"run: {REFERENCE_WARP_STEP}\n" in select + "\n"
    restore = workflow_text.workflow_step_section(
        workflow, "Restore the required WARP 1.0.21"
    )
    assert (
        "if: always() && runner.os == 'Windows' && "
        "steps.dot-warp.outcome != 'skipped'"
    ) in restore
    assert f"run: {REFERENCE_WARP_STEP} -Restore" in restore
    assert workflow_text.workflow_step_after(
        workflow, dot, "Select the reference WARP 1.0.19 for the multi-wave dot"
    )
    assert workflow_text.workflow_step_after(
        workflow, "Restore the required WARP 1.0.21", dot
    )
    assert workflow_text.workflow_step_after(
        workflow, "Upload dot Direct3D evidence", "Restore the required WARP 1.0.21"
    )

    script = REFERENCE_WARP.read_text(encoding="utf-8")
    matrix = {
        match.group(1): (match.group(2), match.group(3))
        for match in re.finditer(
            r'version = "([0-9.]+)"; archiveSHA256 = "([0-9a-f]{64})"; '
            r'dllSHA256 = "([0-9a-f]{64})"',
            workflow,
        )
    }
    reference_archive, reference_dll = matrix["1.0.19"]
    assert f'$reference = "{reference_dll}"' in script
    assert f'(Get-Digest $archive) -ne "{reference_archive}"' in script
    assert "microsoft.direct3d.warp/1.0.19/microsoft.direct3d.warp.1.0.19.nupkg" in (
        script
    )
    assert f'$required = "{matrix["1.0.21"][1]}"' in script
    assert "--require 1.0.19" in workflow
    assert script.count("(Get-Digest $installed) -ne") == 3


def test_mlx_project_porting_workflow_runs_pinned_dot_proofs():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_dot_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX dot Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_DOT_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert 'CROSTL_KEEP_CORPUS_EVIDENCE: "1"' in directx_step
    assert "--junitxml=demo-results/dot/directx.xml" in directx_step
    assert "id: dot-directx" in directx_step
    assert (
        f"{test_path}::test_pinned_mlx_dot_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX dot Direct3D native-loader execution",
        "Checkout current MLX runtime proof corpus",
    )
    upload = workflow_text.workflow_step_section(
        mlx_porting, "Upload dot Direct3D evidence"
    )
    assert "if: always() && runner.os == 'Windows'" in upload
    assert "steps.dot-directx.outcome != 'skipped'" in upload
    assert "mlx-current-upstream/.crosstl-corpus-evidence/dot-directx-*/**" in upload
    assert "demo-results/dot/directx.xml" in upload
    assert "include-hidden-files: true" in upload
    assert "if-no-files-found: error" in upload
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Upload dot Direct3D evidence",
        "Prove pinned MLX dot Direct3D native-loader execution",
    )
    _assert_dot_runs_on_reference_warp(mlx_porting)

    metal_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX dot Metal round-trip compilation",
    )
    assert "if: runner.os == 'macOS'" in metal_step
    assert "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in metal_step
    assert f"{test_path}::test_pinned_mlx_dot_roundtrips_through_metal" in metal_step
    assert "-n auto" in metal_step
    assert "-k" not in metal_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX dot Metal round-trip compilation",
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Validate pinned MLX dot OpenGL artifact",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_DOT_OPENGL_TOOLCHAIN: "1"' in opengl_step
    assert (
        f"{test_path}::test_pinned_mlx_dot_translates_to_guarded_opengl_artifact"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Validate pinned MLX dot OpenGL artifact",
        "Checkout current MLX runtime proof corpus",
    )

    software_step_name = "Prove pinned MLX dot OpenGL software-subgroup execution"
    software_step = workflow_text.workflow_step_section(
        mlx_porting,
        software_step_name,
    )
    assert "if: runner.os == 'Linux'" in software_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in software_step
    )
    assert 'CROSTL_REQUIRE_MLX_DOT_OPENGL_NATIVE_LOADER: "1"' in software_step
    assert 'CROSTL_KEEP_CORPUS_EVIDENCE: "1"' in software_step
    assert "--junitxml=demo-results/dot/opengl.xml" in software_step
    assert "EGL_PLATFORM: surfaceless" in software_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in software_step
    assert "MESA_LOADER_DRIVER_OVERRIDE: llvmpipe" in software_step
    assert "PYOPENGL_PLATFORM: egl" in software_step
    assert (
        f"{test_path}::test_pinned_mlx_dot_executes_with_opengl_software_subgroups"
        in software_step
    )
    assert "-n auto" in software_step
    assert "-k" not in software_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        software_step_name,
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        software_step_name,
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_affine_quantize_opengl_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_quantized_native_loader.py"
    step_name = "Prove pinned MLX affine quantize OpenGL native-loader execution"

    _assert_workflow_triggers(mlx_porting, test_path)
    step = workflow_text.workflow_step_section(mlx_porting, step_name)
    assert "if: runner.os == 'Linux'" in step
    assert "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in step
    assert 'CROSTL_REQUIRE_MLX_QUANTIZED_OPENGL_NATIVE_LOADER: "1"' in step
    assert "EGL_PLATFORM: surfaceless" in step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in step
    assert "PYOPENGL_PLATFORM: egl" in step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_quantized_affine_executes_through_opengl_native_loader" in step
    )
    assert "-n auto" in step
    assert "-k" not in step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        step_name,
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_pinned_unary_proofs():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_unary_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    translation_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Translate pinned MLX unary Square entry",
    )
    assert "if: runner.os" not in translation_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in translation_step
    )
    assert (
        f"{test_path}::test_pinned_mlx_unary_square_translates_to_selected_target"
        in translation_step
    )
    assert "-n auto" in translation_step
    assert "-k" not in translation_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Translate pinned MLX unary Square entry",
        "Checkout current MLX runtime proof corpus",
    )

    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX unary Square Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_UNARY_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_unary_square_executes_through_directx_native_loader"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step

    metal_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX unary Square Metal round-trip",
    )
    assert "if: runner.os == 'macOS'" in metal_step
    assert "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in metal_step
    assert 'CROSTL_REQUIRE_MLX_UNARY_METAL_ROUNDTRIP: "1"' in metal_step
    assert (
        f"{test_path}::test_pinned_mlx_unary_square_roundtrips_through_metal"
        in metal_step
    )
    assert "-n auto" in metal_step
    assert "-k" not in metal_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX unary Square Metal round-trip",
        "Checkout current MLX runtime proof corpus",
    )

    arccos_metal_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX unary ArcCos Metal round-trip",
    )
    assert "if: runner.os == 'macOS'" in arccos_metal_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in arccos_metal_step
    )
    assert 'CROSTL_REQUIRE_MLX_UNARY_METAL_ROUNDTRIP: "1"' in arccos_metal_step
    assert (
        f"{test_path}::test_pinned_mlx_unary_arccos_roundtrips_through_metal"
        in arccos_metal_step
    )
    assert "-n auto" in arccos_metal_step
    assert "-k" not in arccos_metal_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        "Prove pinned MLX unary ArcCos Metal round-trip",
        "Checkout current MLX runtime proof corpus",
    )

    family_metal_job = _workflow_job_section(
        mlx_porting,
        "mlx-unary-metal-roundtrip",
    )
    assert "name: MLX complete unary Metal compilation" in family_metal_job
    assert f"if: {job_condition('mlx-unary-metal-roundtrip')}" in family_metal_job
    assert "runs-on: macOS-latest" in family_metal_job
    assert "timeout-minutes: 75" in family_metal_job
    assert yaml.safe_load(family_metal_job)["mlx-unary-metal-roundtrip"]["needs"] == [
        "ci-plan",
        "mlx-unary-metal-sources",
    ]
    assert "strategy:" not in family_metal_job
    assert 'python-version: "3.12"' in family_metal_job
    assert "xcrun --sdk macosx metal --version" in family_metal_job
    assert "tools/compile_artifact_bundle.py" in family_metal_job
    assert (
        "--contract demos/integrations/mlx/contracts/unary.metal-roundtrip.json"
        in family_metal_job
    )
    assert "--jobs 2 --timeout 120" in family_metal_job
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete unary family Metal round-trips" not in matrix_job

    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX unary Square OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_UNARY_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_unary_square_executes_through_opengl_native_loader"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step

    arccos_translation_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Translate pinned MLX unary ArcCos entry",
    )
    assert "if: runner.os" not in arccos_translation_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in arccos_translation_step
    )
    assert (
        f"{test_path}::test_pinned_mlx_unary_arccos_translates_to_selected_target"
        in arccos_translation_step
    )
    assert "-n auto" in arccos_translation_step
    assert "-k" not in arccos_translation_step

    arccos_directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX unary ArcCos Direct3D native-loader execution",
    )
    assert "if: runner.os == 'Windows'" in arccos_directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in arccos_directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_UNARY_DIRECTX_NATIVE_LOADER: "1"' in (
        arccos_directx_step
    )
    assert (
        f"{test_path}::"
        "test_pinned_mlx_unary_arccos_executes_through_directx_native_loader"
        in arccos_directx_step
    )
    assert "-n auto" in arccos_directx_step
    assert "-k" not in arccos_directx_step

    arccos_opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        "Prove pinned MLX unary ArcCos OpenGL native-loader execution",
    )
    assert "if: runner.os == 'Linux'" in arccos_opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in arccos_opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_UNARY_OPENGL_NATIVE_LOADER: "1"' in (arccos_opengl_step)
    assert "EGL_PLATFORM: surfaceless" in arccos_opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in arccos_opengl_step
    assert "PYOPENGL_PLATFORM: egl" in arccos_opengl_step
    assert (
        f"{test_path}::"
        "test_pinned_mlx_unary_arccos_executes_through_opengl_native_loader"
        in arccos_opengl_step
    )
    assert "-n auto" in arccos_opengl_step
    assert "-k" not in arccos_opengl_step


def test_mlx_project_porting_workflow_runs_unary_complete_opengl_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_unary_complete_opengl.py"

    opengl_job = _workflow_job_section(
        mlx_porting,
        "mlx-unary-complete-opengl-translation",
    )
    assert (
        "name: MLX complete unary OpenGL translation "
        "(shard ${{ matrix.shard_index }} of 5)" in opengl_job
    )
    assert f"if: {job_condition('mlx-unary-complete-opengl-translation')}" in opengl_job
    assert "runs-on: ubuntu-latest" in opengl_job
    assert "timeout-minutes: 120" in opengl_job
    assert "fail-fast: false" in opengl_job
    assert _matrix_values(opengl_job, "shard_index") == {
        "0",
        "1",
        "2",
        "3",
        "4",
    }
    assert 'python-version: "3.12"' in opengl_job
    assert "uses: ./.github/actions/apt-install" in opengl_job
    assert "packages: glslang-tools spirv-tools" in opengl_job
    assert "python -m pip install -e . pytest-xdist" in opengl_job
    assert "glslangValidator --version" in opengl_job
    assert "spirv-val --version" in opengl_job
    assert "Checkout current MLX unary corpus" in opengl_job
    assert fetches(opengl_job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")

    opengl_step = workflow_text.workflow_step_section(
        opengl_job,
        "Prove current MLX complete unary family OpenGL translation",
    )
    assert "if: runner.os" not in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_UNARY_OPENGL_TRANSLATION: "1"' in opengl_step
    assert (
        "CROSTL_MLX_UNARY_OPENGL_SHARD_INDEX: ${{ matrix.shard_index }}" in opengl_step
    )
    assert 'CROSTL_MLX_UNARY_OPENGL_SHARD_COUNT: "5"' in opengl_step
    assert (
        f"{test_path}::test_current_mlx_unary_family_translates_to_opengl"
        in opengl_step
    )
    assert "-n auto" in opengl_step
    assert "-k" not in opengl_step
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete unary family OpenGL translation" not in (
        matrix_job
    )


def test_mlx_project_porting_workflow_runs_unary_complete_directx_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_unary_complete_directx.py"

    directx_job = _workflow_job_section(
        mlx_porting,
        "mlx-unary-complete-directx-translation",
    )
    assert (
        "name: MLX complete unary DirectX translation "
        "(shard ${{ matrix.shard_index }} of 5)" in directx_job
    )
    assert (
        f"if: {job_condition('mlx-unary-complete-directx-translation')}" in directx_job
    )
    assert "runs-on: ubuntu-24.04" in directx_job
    assert "timeout-minutes: 180" in directx_job
    assert "fail-fast: false" in directx_job
    assert _matrix_values(directx_job, "shard_index") == {
        "0",
        "1",
        "2",
        "3",
        "4",
    }
    assert 'python-version: "3.12"' in directx_job
    assert "python -m pip install -e . pytest-xdist" in directx_job
    assert "uses: ./.github/actions/install-linux-dxc" in directx_job
    assert 'pinned: "true"' in directx_job
    assert "shell: pwsh" not in directx_job
    assert "Checkout current MLX unary corpus" in directx_job
    assert fetches(directx_job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")

    directx_step = workflow_text.workflow_step_section(
        directx_job,
        "Prove current MLX complete unary family DirectX translation",
    )
    assert "if: runner.os" not in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_UNARY_DIRECTX_TRANSLATION: "1"' in directx_step
    assert (
        "CROSTL_MLX_UNARY_DIRECTX_SHARD_INDEX: ${{ matrix.shard_index }}"
        in directx_step
    )
    assert 'CROSTL_MLX_UNARY_DIRECTX_SHARD_COUNT: "5"' in directx_step
    assert (
        f"{test_path}::test_current_mlx_unary_family_translates_to_directx"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    _assert_workflow_triggers(mlx_porting, test_path)
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete unary family DirectX translation" not in (
        matrix_job
    )


def test_mlx_project_porting_workflow_runs_binary_complete_metal_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = (
        "demos/integrations/mlx/tests/kernels/test_binary_complete_metal_roundtrip.py"
    )

    sources = _workflow_job_section(mlx_porting, "mlx-binary-metal-sources")
    assert (
        "name: MLX complete binary Metal sources "
        "(shard ${{ matrix.shard_index }} of 24)" in sources
    )
    assert f"if: {job_condition('mlx-binary-metal-sources')}" in sources
    assert "runs-on: ubuntu-24.04" in sources
    assert "timeout-minutes: 180" in sources
    assert "fail-fast: false" in sources
    assert _matrix_values(sources, "shard_index") == {str(index) for index in range(24)}
    assert 'python-version: "3.12"' in sources
    assert "python -m pip install -e . pytest-xdist" in sources
    assert "xcrun" not in sources
    assert 'MLX_CORPUS_COMMIT: "846d176227a0ac13d2667e58d2bb68b322109ab0"' in sources
    assert fetches(sources, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")
    source_step = workflow_text.workflow_step_section(
        sources, "Verify and export complete binary Metal sources"
    )
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in source_step
    )
    assert 'CROSTL_REQUIRE_MLX_BINARY_METAL_SOURCE: "1"' in source_step
    assert (
        "CROSTL_MLX_BINARY_METAL_SHARD_INDEX: ${{ matrix.shard_index }}" in source_step
    )
    assert 'CROSTL_MLX_BINARY_METAL_SHARD_COUNT: "24"' in source_step
    assert 'CROSTL_KEEP_CORPUS_EVIDENCE: "1"' in source_step
    assert (
        "CROSTL_CORPUS_BUNDLE_ROOT: ${{ github.workspace }}/.binary-metal-sources"
        in source_step
    )
    assert (
        f"{test_path}::test_current_mlx_binary_family_exports_native_compilation_bundle"
        in source_step
    )
    assert "-q -n auto --junitxml=binary-metal-source-junit.xml" in source_step
    assert "-k" not in source_step
    for name, artifact in (
        (
            "Retain binary Metal source bundle",
            "binary-metal-sources-${{ matrix.shard_index }}",
        ),
        (
            "Retain binary Metal source evidence",
            "binary-metal-evidence-${{ matrix.shard_index }}",
        ),
    ):
        step = workflow_text.workflow_step_section(sources, name)
        assert "if: always()" in step
        assert "uses: ./demos/integrations/mlx/actions/upload-evidence\n" in step
        assert f"name: {artifact}" in step
        assert "include-hidden-files: true" in step
        assert "if-no-files-found: error" in step

    native = _workflow_job_section(mlx_porting, "mlx-binary-complete-metal-roundtrip")
    assert f"if: {job_condition('mlx-binary-complete-metal-roundtrip')}" in native
    assert yaml.safe_load(native)["mlx-binary-complete-metal-roundtrip"]["needs"] == [
        "ci-plan",
        "mlx-binary-metal-sources",
    ]
    assert "runs-on: macOS-latest" in native
    assert "timeout-minutes: 60" in native
    assert "strategy:" not in native
    assert 'python-version: "3.12"' in native
    assert "xcrun --sdk macosx metal --version" in native
    assert "pytest" not in native
    download = workflow_text.workflow_step_section(
        native, "Download all binary Metal source shards"
    )
    assert "uses: actions/download-artifact@" in download
    assert "pattern: binary-metal-sources-*" in download
    assert "merge-multiple: false" in download
    assert "run-id:" not in download
    compile_step = workflow_text.workflow_step_section(
        native, "Compile every pinned binary Metal artifact"
    )
    assert "python tools/compile_artifact_bundle.py" in compile_step
    assert "--bundle-root .binary-metal-sources" in compile_step
    assert (
        "--contract demos/integrations/mlx/contracts/binary.metal-roundtrip.json"
        in compile_step
    )
    assert "--output-dir .binary-metal-native" in compile_step
    assert "--jobs 2 --timeout 120" in compile_step
    assert (
        """--compiler-command '["xcrun", "-sdk", "macosx", "metal", "-Werror", "-c", "{artifact}", "-o", "{output}"]' """.strip()
        in compile_step
    )
    evidence = workflow_text.workflow_step_section(
        native, "Retain binary Metal native compilation evidence"
    )
    assert "if: always()" in evidence
    assert "uses: ./demos/integrations/mlx/actions/upload-evidence\n" in evidence
    assert "path: .binary-metal-native" in evidence
    assert "include-hidden-files: true" in evidence
    assert "if-no-files-found: error" in evidence
    for step in (source_step, compile_step):
        assert "if:" not in step
    for job in (sources, native):
        assert "continue-on-error" not in job
    for path in (
        test_path,
        "tools/compile_artifact_bundle.py",
        "tests/test_compile_artifact_bundle.py",
    ):
        _assert_workflow_triggers(mlx_porting, path)


@pytest.mark.parametrize(
    "family,artifact_count",
    [("binary", 4122), ("reduce", 2396), ("copy", 2496), ("quantized", 2052)],
)
def test_metal_report_describes_split_ci(family, artifact_count):
    gaps = json.loads((ROOT / "demos/integrations/mlx/expected-gaps.json").read_text())
    status = gaps[f"{family}_metal_roundtrip_status"]
    workflow = _workflow_texts()["demo-project-testing.yml"]
    source_job = _workflow_job_section(workflow, f"mlx-{family}-metal-sources")
    source = status["translation_validation"]
    assert f"runs-on: {source['platform']}" in source_job
    assert source["test"] in source_job
    assert len(_matrix_values(source_job, "shard_index")) == source["ci_shard_count"]
    native_job = _workflow_job_section(
        workflow, f"mlx-{family}-complete-metal-roundtrip"
    )
    assert status["native_validation"]["ci_job_count"] == 1
    assert status["native_validation"]["bundle_compiler"] in native_job
    assert (
        source["artifact_count"]
        == status["native_validation"]["compiled_artifact_count"]
        == artifact_count
    )


def test_mlx_project_porting_workflow_runs_binary_complete_opengl_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_binary_complete_opengl.py"

    binary_opengl_job = _workflow_job_section(
        mlx_porting,
        "mlx-binary-complete-opengl-translation",
    )
    assert (
        "name: MLX complete binary OpenGL translation "
        "(shard ${{ matrix.shard_index }} of 24)" in binary_opengl_job
    )
    assert (
        f"if: {job_condition('mlx-binary-complete-opengl-translation')}"
        in binary_opengl_job
    )
    assert "runs-on: ubuntu-latest" in binary_opengl_job
    assert "timeout-minutes: 240" in binary_opengl_job
    assert "fail-fast: false" in binary_opengl_job
    assert _matrix_values(binary_opengl_job, "shard_index") == {
        str(index) for index in range(24)
    }
    assert 'python-version: "3.12"' in binary_opengl_job
    assert "uses: ./.github/actions/apt-install" in binary_opengl_job
    assert "packages: glslang-tools spirv-tools" in binary_opengl_job
    assert "python -m pip install -e . pytest-xdist" in binary_opengl_job
    assert "glslangValidator --version" in binary_opengl_job
    assert "spirv-val --version" in binary_opengl_job
    assert "Checkout current MLX binary corpus" in binary_opengl_job
    assert fetches(binary_opengl_job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")

    binary_opengl_step = workflow_text.workflow_step_section(
        binary_opengl_job,
        "Prove current MLX complete binary family OpenGL translation",
    )
    assert "if: runner.os" not in binary_opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in binary_opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_BINARY_OPENGL_TRANSLATION: "1"' in binary_opengl_step
    assert (
        "CROSTL_MLX_BINARY_OPENGL_SHARD_INDEX: ${{ matrix.shard_index }}"
        in binary_opengl_step
    )
    assert 'CROSTL_MLX_BINARY_OPENGL_SHARD_COUNT: "24"' in binary_opengl_step
    assert (
        f"{test_path}::test_current_mlx_binary_family_translates_to_opengl"
        in binary_opengl_step
    )
    assert "-n auto" in binary_opengl_step
    assert "-k" not in binary_opengl_step
    _assert_workflow_triggers(mlx_porting, test_path)
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete binary family OpenGL translation" not in (
        matrix_job
    )


def test_mlx_project_porting_workflow_runs_binary_complete_directx_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_binary_complete_directx.py"

    directx_job = _workflow_job_section(
        mlx_porting,
        "mlx-binary-complete-directx-translation",
    )
    assert (
        "name: MLX complete binary DirectX translation "
        "(shard ${{ matrix.shard_index }} of 24)" in directx_job
    )
    assert (
        f"if: {job_condition('mlx-binary-complete-directx-translation')}" in directx_job
    )
    assert "runs-on: ubuntu-24.04" in directx_job
    assert "timeout-minutes: 240" in directx_job
    assert "fail-fast: false" in directx_job
    assert _matrix_values(directx_job, "shard_index") == {
        str(index) for index in range(24)
    }
    assert 'python-version: "3.12"' in directx_job
    assert "python -m pip install -e . pytest-xdist" in directx_job
    assert "persist-credentials: false" in directx_job
    assert "continue-on-error" not in directx_job
    assert "uses: ./.github/actions/install-linux-dxc" in directx_job
    assert 'pinned: "true"' in directx_job
    assert "shell: pwsh" not in directx_job
    assert "Checkout current MLX binary corpus" in directx_job
    assert fetches(directx_job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")

    directx_step = workflow_text.workflow_step_section(
        directx_job,
        "Prove current MLX complete binary family DirectX translation",
    )
    assert "if: runner.os" not in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_BINARY_DIRECTX_TRANSLATION: "1"' in directx_step
    assert (
        "CROSTL_MLX_BINARY_DIRECTX_SHARD_INDEX: ${{ matrix.shard_index }}"
        in directx_step
    )
    assert 'CROSTL_MLX_BINARY_DIRECTX_SHARD_COUNT: "24"' in directx_step
    assert (
        f"{test_path}::test_current_mlx_binary_family_translates_to_directx"
        in directx_step
    )
    assert "-n auto" in directx_step
    assert "-k" not in directx_step
    _assert_workflow_triggers(mlx_porting, test_path)
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete binary family DirectX translation" not in (
        matrix_job
    )


def test_mlx_project_porting_workflow_runs_current_fft_runtime_proofs():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    step_name = "Prove current MLX FFT Direct3D native-loader execution"
    step = workflow_text.workflow_step_section(mlx_porting, step_name)

    assert "if: runner.os == 'Windows'" in step
    assert (
        "CROSTL_MLX_CURRENT_ROOT: ${{ github.workspace }}/mlx-current-upstream" in step
    )
    assert 'CROSTL_REQUIRE_MLX_FFT_DIRECTX_NATIVE_LOADER: "1"' in step
    assert "python -m pytest -q -n auto" in step
    assert (
        "demos/integrations/mlx/tests/kernels/test_fft_native_loader.py::"
        "test_current_mlx_fft_executes_through_directx_native_loader" in step
    )
    assert "-k" not in step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        step_name,
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step_name = "Prove current MLX FFT OpenGL native-loader execution"
    opengl_step = workflow_text.workflow_step_section(mlx_porting, opengl_step_name)
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_CURRENT_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_FFT_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "MESA_LOADER_DRIVER_OVERRIDE: llvmpipe" in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert "python -m pytest -q -n auto" in opengl_step
    assert (
        "demos/integrations/mlx/tests/kernels/test_fft_native_loader.py::"
        "test_current_mlx_fft_executes_through_opengl_native_loader" in opengl_step
    )
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Checkout current MLX runtime proof corpus",
    )


@pytest.mark.parametrize(
    "revision,target,platform,runner,root",
    (
        ("pinned", "directx", "Direct3D", "Windows", "mlx-upstream"),
        ("current", "directx", "Direct3D", "Windows", "mlx-current-upstream"),
        ("current", "opengl", "OpenGL", "Linux", "mlx-current-upstream"),
    ),
)
def test_fft_native_evidence_upload_follows_required_execution(
    revision, target, platform, runner, root
):
    workflow = _workflow_texts()["demo-project-testing.yml"]
    name = f"Prove {revision} MLX FFT {platform} native-loader execution"
    proof = workflow_text.workflow_step_section(workflow, name)
    assert 'CROSTL_KEEP_CORPUS_EVIDENCE: "1"' in proof
    assert f"--junitxml=demo-results/fft/{revision}-{target}.xml" in proof
    assert "continue-on-error" not in proof
    upload_name = f"Upload FFT {platform} evidence"
    upload = workflow_text.workflow_step_section(workflow, upload_name)
    condition = " ".join(upload.split())
    assert f"always() && runner.os == '{runner}'" in condition
    if target == "directx":
        assert f"id: fft_{revision}_directx" in proof
        for producer in ("pinned", "current"):
            assert (
                'contains(fromJSON(\'["success","failure","cancelled"]\'), '
                f"steps.fft_{producer}_directx.outcome)"
            ) in condition
    else:
        assert "id: fft_current_opengl" in proof
        assert (
            'contains(fromJSON(\'["success","failure","cancelled"]\'), '
            "steps.fft_current_opengl.outcome)"
        ) in condition
    assert f"{root}/.crosstl-corpus-evidence/fft-{target}-*/**" in upload
    assert "demo-results/fft/" in upload
    assert "include-hidden-files: true" in upload
    assert "if-no-files-found: error" in upload
    assert "retention-days: 14" in upload
    assert workflow_text.workflow_step_after(workflow, upload_name, name)


def test_mlx_project_porting_workflow_runs_current_gemv_runtime_proofs():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_gemv_native_loader.py"

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step_name = "Prove current MLX GEMV Direct3D native-loader execution"
    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        directx_step_name,
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_GEMV_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert "python -m pytest -q -n auto" in directx_step
    assert (
        f"{test_path}::"
        "test_current_mlx_gemv_executes_through_directx_native_loader" in directx_step
    )
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        directx_step_name,
        "Checkout current MLX runtime proof corpus",
    )

    software_step_name = "Validate Direct3D software subgroup shuffle execution"
    software_step = workflow_text.workflow_job_step_section(
        mlx_porting, "translator-native", software_step_name
    )
    assert "if: runner.os == 'Windows'" in software_step
    assert 'CROSTL_RUN_DIRECTX_SOFTWARE_SUBGROUP_DEVICE_TEST: "1"' in software_step
    assert "python -m pytest -q -n auto" in software_step
    assert (
        "tests/test_translator/test_native_runtime_drivers.py::"
        "test_directx_compute_runtime_executes_software_subgroup_shuffle_on_device"
        in software_step
    )
    assert "-k" not in software_step

    opengl_step_name = "Prove current MLX GEMV OpenGL native-loader execution"
    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        opengl_step_name,
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_GEMV_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "MESA_LOADER_DRIVER_OVERRIDE: llvmpipe" in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert "python -m pytest -q -n auto" in opengl_step
    assert (
        f"{test_path}::"
        "test_current_mlx_gemv_executes_with_opengl_software_subgroups" in opengl_step
    )
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_runs_current_mxfp4_runtime_proofs():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = (
        "demos/integrations/mlx/tests/kernels/test_fp_quantized_native_loader.py"
    )

    _assert_workflow_triggers(mlx_porting, test_path)
    directx_step_name = "Prove current MLX MXFP4 Direct3D native-loader execution"
    directx_step = workflow_text.workflow_step_section(
        mlx_porting,
        directx_step_name,
    )
    assert "if: runner.os == 'Windows'" in directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_MXFP4_DIRECTX_NATIVE_LOADER: "1"' in directx_step
    assert "python -m pytest -q -n auto" in directx_step
    assert (
        f"{test_path}::"
        "test_current_mlx_mxfp4_executes_through_directx_native_loader" in directx_step
    )
    assert "-k" not in directx_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        directx_step_name,
        "Checkout current MLX runtime proof corpus",
    )

    opengl_step_name = "Prove current MLX MXFP4 OpenGL native-loader execution"
    opengl_step = workflow_text.workflow_step_section(
        mlx_porting,
        opengl_step_name,
    )
    assert "if: runner.os == 'Linux'" in opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_MXFP4_OPENGL_NATIVE_LOADER: "1"' in opengl_step
    assert "EGL_PLATFORM: surfaceless" in opengl_step
    assert 'LIBGL_ALWAYS_SOFTWARE: "1"' in opengl_step
    assert "MESA_LOADER_DRIVER_OVERRIDE: llvmpipe" in opengl_step
    assert "PYOPENGL_PLATFORM: egl" in opengl_step
    assert "python -m pytest -q -n auto" in opengl_step
    assert (
        f"{test_path}::"
        "test_current_mlx_mxfp4_executes_with_opengl_software_subgroups" in opengl_step
    )
    assert "-k" not in opengl_step
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Install Linux runtime dependencies",
    )
    assert workflow_text.workflow_step_after(
        mlx_porting,
        opengl_step_name,
        "Checkout current MLX runtime proof corpus",
    )


def test_mlx_project_porting_workflow_installs_pinned_warp_runtime():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    step_name = "Install pinned Windows WARP runtime"
    step = workflow_text.workflow_step_section(mlx_porting, step_name)

    assert workflow_text.workflow_step_after(
        mlx_porting,
        step_name,
        "Install Windows Direct3D runtime dependencies",
    )
    assert "if: runner.os == 'Windows'" in step
    assert 'warpVersion = "1.0.21"' in step
    assert "ea44b77eb30eec14427193e20f40cdb2e4c31ed11ab39cb880538fdf4bac2681" in step
    assert "api.nuget.org/v3-flatcontainer/microsoft.direct3d.warp" in step
    assert "Get-FileHash -Path $archive -Algorithm SHA256" in step
    assert '"build\\native\\bin\\x64\\d3d10warp.dll"' in step
    assert 'Join-Path $env:pythonLocation "d3d10warp.dll"' in step
    assert "Get-FileHash -Path $pythonWarp -Algorithm SHA256" in step


def test_mlx_project_porting_workflow_runs_copy_complete_opengl_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_copy_complete_opengl.py"

    copy_opengl_job = _workflow_job_section(
        mlx_porting,
        "mlx-copy-complete-opengl-translation",
    )
    assert (
        "name: MLX complete copy OpenGL translation "
        "(shard ${{ matrix.shard_index }} of 24)" in copy_opengl_job
    )
    assert (
        f"if: {job_condition('mlx-copy-complete-opengl-translation')}"
        in copy_opengl_job
    )
    assert "runs-on: ubuntu-latest" in copy_opengl_job
    assert "timeout-minutes: 180" in copy_opengl_job
    assert "fail-fast: false" in copy_opengl_job
    assert _matrix_values(copy_opengl_job, "shard_index") == {
        str(index) for index in range(24)
    }
    assert 'python-version: "3.12"' in copy_opengl_job
    assert "uses: ./.github/actions/apt-install" in copy_opengl_job
    assert "packages: glslang-tools spirv-tools" in copy_opengl_job
    assert "python -m pip install -e . pytest-xdist" in copy_opengl_job
    assert "glslangValidator --version" in copy_opengl_job
    assert "spirv-val --version" in copy_opengl_job
    assert "Checkout current MLX copy corpus" in copy_opengl_job
    assert fetches(copy_opengl_job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")

    copy_opengl_step = workflow_text.workflow_step_section(
        copy_opengl_job,
        "Prove current MLX complete copy family OpenGL translation",
    )
    assert "if: runner.os" not in copy_opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in copy_opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_COPY_OPENGL_TRANSLATION: "1"' in copy_opengl_step
    assert (
        "CROSTL_MLX_COPY_OPENGL_SHARD_INDEX: ${{ matrix.shard_index }}"
        in copy_opengl_step
    )
    assert 'CROSTL_MLX_COPY_OPENGL_SHARD_COUNT: "24"' in copy_opengl_step
    assert (
        f"{test_path}::test_current_mlx_copy_family_translates_to_opengl"
        in copy_opengl_step
    )
    assert "-n auto" in copy_opengl_step
    assert "-k" not in copy_opengl_step
    _assert_workflow_triggers(mlx_porting, test_path)
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete copy family OpenGL translation" not in (
        matrix_job
    )


def test_mlx_project_porting_workflow_runs_copy_complete_directx_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_copy_complete_directx.py"

    copy_directx_job = _workflow_job_section(
        mlx_porting,
        "mlx-copy-complete-directx-translation",
    )
    assert (
        "name: MLX complete copy DirectX translation "
        "(shard ${{ matrix.shard_index }} of 24)" in copy_directx_job
    )
    assert (
        f"if: {job_condition('mlx-copy-complete-directx-translation')}"
        in copy_directx_job
    )
    assert "runs-on: ubuntu-24.04" in copy_directx_job
    assert "timeout-minutes: 180" in copy_directx_job
    assert "fail-fast: false" in copy_directx_job
    assert _matrix_values(copy_directx_job, "shard_index") == {
        str(index) for index in range(24)
    }
    assert 'python-version: "3.12"' in copy_directx_job
    assert "python -m pip install -e . pytest-xdist" in copy_directx_job
    assert "uses: ./.github/actions/install-linux-dxc" in copy_directx_job
    assert 'pinned: "true"' in copy_directx_job
    assert "shell: pwsh" not in copy_directx_job
    assert "Checkout current MLX copy corpus" in copy_directx_job
    assert fetches(copy_directx_job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")

    copy_directx_step = workflow_text.workflow_step_section(
        copy_directx_job,
        "Prove current MLX complete copy family DirectX translation",
    )
    assert "if: runner.os" not in copy_directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in copy_directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_COPY_DIRECTX_TRANSLATION: "1"' in (copy_directx_step)
    assert (
        "CROSTL_MLX_COPY_DIRECTX_SHARD_INDEX: ${{ matrix.shard_index }}"
        in copy_directx_step
    )
    assert 'CROSTL_MLX_COPY_DIRECTX_SHARD_COUNT: "24"' in copy_directx_step
    assert (
        f"{test_path}::test_current_mlx_copy_family_translates_to_directx"
        in copy_directx_step
    )
    assert "-n auto" in copy_directx_step
    assert "-k" not in copy_directx_step
    _assert_workflow_triggers(mlx_porting, test_path)
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete copy family DirectX translation" not in (
        matrix_job
    )


@pytest.mark.parametrize("family", ("unary", "reduce", "copy", "quantized"))
def test_mlx_project_porting_workflow_runs_complete_metal_proof(family):
    workflow = _workflow_texts()["demo-project-testing.yml"]
    jobs = yaml.safe_load(workflow)["jobs"]

    def family_job(value):
        if isinstance(value, str):
            return value.replace("binary", family).replace("BINARY", family.upper())
        if isinstance(value, list):
            return [family_job(item) for item in value]
        if isinstance(value, dict):
            return {family_job(key): family_job(item) for key, item in value.items()}
        return value

    # Every family requires the same complete source/consumer policy above.
    for suffix in ("metal-sources", "complete-metal-roundtrip"):
        expected = family_job(jobs[f"mlx-binary-{suffix}"])
        actual_suffix = suffix
        if family == "unary":
            expected["timeout-minutes"] = 75
            if suffix == "metal-sources":
                expected["name"] = expected["name"].replace("of 24", "of 5")
                expected["strategy"]["matrix"]["shard_index"] = list(range(5))
                for step in expected["steps"]:
                    if "exports_native_compilation_bundle" in step.get("run", ""):
                        step["env"]["CROSTL_MLX_UNARY_METAL_SHARD_COUNT"] = "5"
                        step["run"] = step["run"].replace(
                            "test_unary_complete_metal_roundtrip.py",
                            "test_unary_native_loader.py",
                        )
            else:
                actual_suffix = "metal-roundtrip"
                expected["concurrency"]["group"] = expected["concurrency"][
                    "group"
                ].replace("complete-metal-roundtrip", "metal-roundtrip")
        if family == "quantized":
            for step in expected["steps"]:
                command = step.get("run", "")
                if "exports_native_compilation_bundle" in command:
                    selector = (
                        "demos/integrations/mlx/tests/kernels/"
                        "test_quantized_complete_metal_roundtrip.py::"
                    )
                    step["run"] = command.replace(
                        selector,
                        selector
                        + "test_current_mlx_quantized_metal_discovery_matches_contract "
                        + selector,
                    )
                elif "compile_artifact_bundle.py" in command:
                    step["run"] = command.replace(
                        '"metal", "-Werror"', '"metal", "-std=metal3.1", "-Werror"'
                    )
        # Each job runs when the plan names it.
        expected["if"] = job_condition(f"mlx-{family}-{actual_suffix}")
        actual = jobs[f"mlx-{family}-{actual_suffix}"]
        if family == "quantized" and suffix == "complete-metal-roundtrip":
            # The separate native-affine policy test covers these extra steps.
            extra_steps = {
                "Checkout original quantized kernels",
                "Verify affine Metal numerical roundtrip",
            }
            assert [
                step["name"] for step in actual["steps"] if step["name"] in extra_steps
            ] == [
                "Checkout original quantized kernels",
                "Verify affine Metal numerical roundtrip",
            ]
            actual = {
                **actual,
                "env": dict(actual["env"]),
                "steps": [
                    step for step in actual["steps"] if step["name"] not in extra_steps
                ],
            }
            assert (
                actual["env"].pop("MLX_CORPUS_COMMIT")
                == "846d176227a0ac13d2667e58d2bb68b322109ab0"
            )
        assert actual == expected
    _assert_workflow_triggers(
        workflow,
        (
            "demos/integrations/mlx/tests/kernels/test_unary_native_loader.py"
            if family == "unary"
            else f"demos/integrations/mlx/tests/kernels/test_{family}_complete_metal_roundtrip.py"
        ),
    )


def test_mlx_project_porting_workflow_requires_quantized_wide_opengl_compilation():
    workflow = _workflow_texts()["demo-project-testing.yml"]
    job = _workflow_job_section(workflow, "mlx-quantized-wide-opengl")
    test_path = "demos/integrations/mlx/tests/kernels/test_quantized_wide_opengl.py"

    assert "runs-on: ubuntu-latest" in job
    assert "timeout-minutes: 60" in job
    assert "persist-credentials: false" in job
    assert "continue-on-error" not in job
    assert "uses: ./.github/actions/apt-install" in job
    assert "packages: glslang-tools spirv-tools" in job
    assert fetches(job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")
    assert 'CROSTL_REQUIRE_MLX_QUANTIZED_WIDE_OPENGL: "1"' in job
    assert "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream" in job
    assert "python -m pytest -q -n auto" in job
    assert test_path in job
    assert "--junitxml=quantized-wide-junit.xml" in job
    assert "--basetemp=quantized-wide-results" in job
    assert "if: always()" in job
    assert "if-no-files-found: error" in job
    _assert_workflow_triggers(workflow, test_path)


def test_mlx_project_porting_workflow_runs_reduce_complete_opengl_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_reduce_complete_opengl.py"

    reduce_opengl_job = _workflow_job_section(
        mlx_porting,
        "mlx-reduce-complete-opengl-translation",
    )
    assert (
        "name: MLX complete reduce OpenGL translation "
        "(shard ${{ matrix.shard_index }} of 24)" in reduce_opengl_job
    )
    assert (
        f"if: {job_condition('mlx-reduce-complete-opengl-translation')}"
        in reduce_opengl_job
    )
    assert "runs-on: ubuntu-latest" in reduce_opengl_job
    assert "timeout-minutes: 180" in reduce_opengl_job
    assert "fail-fast: false" in reduce_opengl_job
    assert _matrix_values(reduce_opengl_job, "shard_index") == {
        str(index) for index in range(24)
    }
    assert 'python-version: "3.12"' in reduce_opengl_job
    assert "uses: ./.github/actions/apt-install" in reduce_opengl_job
    assert "packages: glslang-tools spirv-tools" in reduce_opengl_job
    assert "python -m pip install -e . pytest-xdist" in reduce_opengl_job
    assert "glslangValidator --version" in reduce_opengl_job
    assert "spirv-val --version" in reduce_opengl_job
    assert "Checkout current MLX reduce corpus" in reduce_opengl_job
    assert fetches(reduce_opengl_job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")

    reduce_opengl_step = workflow_text.workflow_step_section(
        reduce_opengl_job,
        "Prove current MLX complete reduce family OpenGL translation",
    )
    assert "if: runner.os" not in reduce_opengl_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in reduce_opengl_step
    )
    assert 'CROSTL_REQUIRE_MLX_REDUCE_OPENGL_TRANSLATION: "1"' in reduce_opengl_step
    assert (
        "CROSTL_MLX_REDUCE_OPENGL_SHARD_INDEX: ${{ matrix.shard_index }}"
        in reduce_opengl_step
    )
    assert 'CROSTL_MLX_REDUCE_OPENGL_SHARD_COUNT: "24"' in reduce_opengl_step
    assert (
        f"{test_path}::test_current_mlx_reduce_family_translates_to_opengl"
        in reduce_opengl_step
    )
    assert "-n auto" in reduce_opengl_step
    assert "-k" not in reduce_opengl_step
    _assert_workflow_triggers(mlx_porting, test_path)
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete reduce family OpenGL translation" not in (
        matrix_job
    )


def test_mlx_project_porting_workflow_runs_reduce_complete_directx_proof():
    mlx_porting = _workflow_texts().get("demo-project-testing.yml", "")
    test_path = "demos/integrations/mlx/tests/kernels/test_reduce_complete_directx.py"

    reduce_directx_job = _workflow_job_section(
        mlx_porting,
        "mlx-reduce-complete-directx-translation",
    )
    assert (
        "name: MLX complete reduce DirectX translation "
        "(shard ${{ matrix.shard_index }} of 24)" in reduce_directx_job
    )
    assert (
        f"if: {job_condition('mlx-reduce-complete-directx-translation')}"
        in reduce_directx_job
    )
    assert "runs-on: ubuntu-24.04" in reduce_directx_job
    assert "timeout-minutes: 240" in reduce_directx_job
    assert "fail-fast: false" in reduce_directx_job
    assert _matrix_values(reduce_directx_job, "shard_index") == {
        str(index) for index in range(24)
    }
    assert 'python-version: "3.12"' in reduce_directx_job
    assert "python -m pip install -e . pytest-xdist" in reduce_directx_job
    assert "uses: ./.github/actions/install-linux-dxc" in reduce_directx_job
    assert 'pinned: "true"' in reduce_directx_job
    assert "shell: pwsh" not in reduce_directx_job
    assert "Checkout current MLX reduce corpus" in reduce_directx_job
    assert fetches(reduce_directx_job, "$MLX_CORPUS_COMMIT", "mlx-current-upstream")

    reduce_directx_step = workflow_text.workflow_step_section(
        reduce_directx_job,
        "Prove current MLX complete reduce family DirectX translation",
    )
    assert "if: runner.os" not in reduce_directx_step
    assert (
        "CROSTL_MLX_ROOT: ${{ github.workspace }}/mlx-current-upstream"
        in reduce_directx_step
    )
    assert 'CROSTL_REQUIRE_MLX_REDUCE_DIRECTX_TRANSLATION: "1"' in (reduce_directx_step)
    assert (
        "CROSTL_MLX_REDUCE_DIRECTX_SHARD_INDEX: ${{ matrix.shard_index }}"
        in reduce_directx_step
    )
    assert 'CROSTL_MLX_REDUCE_DIRECTX_SHARD_COUNT: "24"' in reduce_directx_step
    assert (
        f"{test_path}::test_current_mlx_reduce_family_translates_to_directx"
        in reduce_directx_step
    )
    assert "-n auto" in reduce_directx_step
    assert "-k" not in reduce_directx_step
    _assert_workflow_triggers(mlx_porting, test_path)
    matrix_job = _workflow_job_section(mlx_porting, "mlx-metal-porting")
    assert "Prove current MLX complete reduce family DirectX translation" not in (
        matrix_job
    )


def test_atomic_stores_and_pinned_scatter_are_required_on_each_native_target():
    from demos.integrations.mlx.tests.kernels.test_scatter_axis_runtime import (
        REQUIRE_ENV as SCATTER_ENV,
    )
    from tests import workflow_text

    workflow = (
        Path(__file__).resolve().parents[4]
        / ".github/workflows/demo-project-testing.yml"
    ).read_text()
    for name in (
        "Validate general gather and empty arrays",
        "Validate indexed DirectX gather and resource aggregates",
        "Validate indexed OpenGL gather and resource aggregates",
    ):
        step = workflow_text.workflow_step_section(workflow, name)
        assert f'{STORE_ENV}: "1"' in step
        assert f'{WORD_VIEW_ENV}: "1"' in step
        assert f'{SCATTER_ENV}: "1"' in step
        assert "test_atomic_store_runtime.py" in step
        assert "test_storage_word_views.py" in step
        assert "test_scatter_axis_runtime.py" in step
        timeout = 1800 if name == "Validate general gather and empty arrays" else 1200
        assert f"--timeout-seconds {timeout}" in step
        assert "if:" not in step and "continue-on-error" not in workflow


def test_metal_constant_initializers_execute_on_the_native_metal_leg():
    from tests import workflow_text
    from tests.test_translator.test_metal_constant_constructor_initializers import (
        REQUIRE_ENV,
    )

    workflow = (
        Path(__file__).resolve().parents[4]
        / ".github/workflows/demo-project-testing.yml"
    ).read_text()
    step = workflow_text.workflow_step_section(
        workflow, "Validate general gather and empty arrays"
    )
    assert f'{REQUIRE_ENV}: "1"' in step
    assert "test_metal_constant_constructor_initializers.py" in step
