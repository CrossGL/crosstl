"""Scheduled runtime jobs must actually exercise their selected tests."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/full-tests.yml"


def _step(job, name):
    return next(step for step in job["steps"] if step.get("name") == name)


def test_directx_parity_runs_with_the_provisioned_windows_smoke_job():
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    parity = jobs["runtime-parity"]
    adapters = parity["strategy"]["matrix"]["include"]
    assert {leg["adapter"] for leg in adapters} == {"metal", "opengl", "vulkan"}
    windows = jobs["directx-native-runtime-smoke"]
    assert windows["name"] == "Direct3D 12 Native Runtime Smoke (Windows)"
    assert windows["runs-on"] == "windows-latest"
    compiler = _step(windows, "Install DirectX Shader Compiler")
    setup = _step(windows, "Install Direct3D runtime dependencies")
    adapter = _step(windows, "Run runtime parity tests")
    smoke = _step(windows, "Run native Direct3D runtime smoke test")
    indices = [
        windows["steps"].index(step) for step in (compiler, setup, adapter, smoke)
    ]
    assert indices == sorted(indices)
    assert "GITHUB_PATH" in compiler["run"]
    assert "directx-runtime" in setup["run"] and "test" in setup["run"]
    for step in (adapter, smoke):
        assert not step.get("if") and not step.get("continue-on-error")
    assert "test_runtime_verification.py" in adapter["run"]
    assert "runtime_parity" in adapter["run"]
    assert "tools.pytest_required" in adapter["run"]
    assert smoke["env"]["CROSSTL_REQUIRE_DIRECTX_SMOKE"] == "1"
    assert "directx_runtime_smoke.py" in smoke["run"]
    assert jobs["result"]["name"] == "Complete Test Suite result"
    assert {"directx-native-runtime-smoke", "runtime-parity"} <= set(
        jobs["result"]["needs"]
    )


def test_missing_adapter_tools_fail_the_scheduled_job(tmp_path):
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    parity = jobs["runtime-parity"]
    probe = _step(parity, "Probe runtime parity adapter availability")
    script = probe["run"].partition("python - <<'PY'\n")[2].rpartition("\nPY")[0]
    assert script
    for leg in parity["strategy"]["matrix"]["include"]:
        if leg["adapter"] == "vulkan":
            assert "glslangValidator" in leg["required_tools"].split(",")
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={
                **os.environ,
                "PATH": str(tmp_path),
                "GITHUB_OUTPUT": str(tmp_path / "output"),
                "RUNTIME_PARITY_ADAPTER": leg["adapter"],
                "RUNTIME_PARITY_REQUIRED_TOOLS": leg["required_tools"],
            },
            text=True,
            capture_output=True,
        )
        assert result.returncode != 0
        assert leg["adapter"] in result.stderr
        assert all(name in result.stderr for name in leg["required_tools"].split(","))
    for name in ("Run runtime parity tests", "Run OpenGL compute runtime test"):
        step = _step(parity, name)
        assert "tools.pytest_required" in step["run"]
        assert "available" not in step.get("if", "")


@pytest.mark.parametrize("skip", ["case", "module", "empty", ""])
def test_required_checks_keep_real_passes_and_reject_skips(tmp_path, skip):
    path = tmp_path / "test_adapter.py"
    path.write_text(
        "import pytest\n"
        "def test_control(): pass\n"
        "def test_excluded(): pytest.skip()\n"
        "def test_device():\n"
        + ("    pytest.skip('no adapter')\n" if skip == "case" else "    pass\n"),
        encoding="utf-8",
    )
    paths = [str(path)]
    if skip in ("module", "empty"):
        driver = tmp_path / "test_driver.py"
        driver.write_text(
            (
                "import pytest\npytest.skip('no driver', allow_module_level=True)\n"
                if skip == "module"
                else "def test_excluded(): pass\n"
            ),
            encoding="utf-8",
        )
        paths.append(str(driver))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.pytest_required",
            "-q",
            *paths,
            "-k",
            "not excluded",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == int(bool(skip))
    if skip:
        missing = "test_device" if skip == "case" else "test_driver.py"
        assert missing in result.stderr
        assert "test_control" not in result.stderr
        assert "test_excluded" not in result.stderr
    else:
        assert "2 passed" in result.stdout


def test_scheduled_linux_coverage_runs_resource_controls_after_upload():
    workflow = yaml.safe_load(
        WORKFLOW.with_name("coverage.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["linux"]
    check = _step(job, "Check texture, image and counter readbacks on Mesa")
    before = job["steps"][: job["steps"].index(check)]
    assert any(
        step.get("uses", "").startswith("actions/upload-artifact@")
        and step["with"]["name"] == "coverage-linux"
        for step in before
    )
    for name in (
        "Install pinned Linux DXC",
        "Install pinned glslang and SPIRV-Tools",
        "Install Mesa llvmpipe and lavapipe",
        "Install naga",
    ):
        assert _step(job, name) in before
    assert (
        check["if"]
        == "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    )
    assert not check.get("continue-on-error")
    assert check["env"]["CROSSTL_CONFORMANCE_NATIVE"] == "1"
    assert check["env"]["CROSSTL_CONFORMANCE_MESA"] == "host"
    assert check["run"].split() == [
        "python",
        "-m",
        "tools.pytest_required",
        "-q",
        "-rs",
        "tests/conformance/test_glsl_resources.py::test_coverage_compares_resource_reads_on_llvmpipe",
        "tests/conformance/test_vulkan_resources.py::test_coverage_compares_resource_reads_on_lavapipe",
        "tests/conformance/test_vulkan_resources.py::test_lavapipe_compares_storage_image_sample_counts",
        "tests/conformance/test_vulkan_resources.py::test_wgsl_reads_the_same_row_and_layer_as_hlsl",
    ]
