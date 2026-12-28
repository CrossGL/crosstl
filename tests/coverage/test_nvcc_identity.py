"""Compiler upgrades must invalidate every verdict that depends on nvcc."""

from types import SimpleNamespace

import pytest

from tools.coverage import optix, report, runner, validators
from tools.coverage.model import Feature, Result


@pytest.fixture
def nvcc(monkeypatch):
    banner = SimpleNamespace(
        returncode=0,
        stdout="nvcc: NVIDIA (R) Cuda compiler driver\n",
        stderr="",
    )
    monkeypatch.setattr(validators, "command", lambda tool: (tool,))
    monkeypatch.setattr(validators.subprocess, "run", lambda *args, **kw: banner)
    runner._checker.cache_clear()
    validators.version.cache_clear()
    yield banner
    runner._checker.cache_clear()
    validators.version.cache_clear()


@pytest.mark.parametrize(
    "language,target", [("cuda", ""), ("slang", "cuda"), ("slang", "optix")]
)
def test_a_new_nvcc_build_rechecks_the_same_source(
    monkeypatch, tmp_path, nvcc, language, target
):
    calls = []

    def compile_probe(*args):
        calls.append(args)
        return validators.Verdict(len(calls) == 1, "rejected by new build")

    monkeypatch.setattr(runner, "_verdicts", tmp_path)
    monkeypatch.setattr(validators, "validate", compile_probe)
    nvcc.stdout += "Cuda compilation tools, release 13.0, V13.0.88\nBuild cuda_13.0.r13.0/compiler.36424714_0\n"
    args = (language, "probe", "compute", "main", target)
    assert runner._verdict(*args).accepted
    assert runner._verdict(*args).accepted
    assert len(calls) == 1
    assert "13.0.88" in validators.version("nvcc")
    # Another worker observes a new build with the same first line and release number.
    nvcc.stdout = nvcc.stdout.replace("36424714", "36424715")
    runner._checker.cache_clear()
    validators.version.cache_clear()
    assert not runner._verdict(*args).accepted
    assert not runner._verdict(*args).accepted
    assert len(calls) == 2


def test_the_release_can_appear_on_stderr_without_a_build(nvcc):
    nvcc.stderr = "Cuda compilation tools, release 12.9, V12.9.86"
    assert validators.version("nvcc") == nvcc.stderr


@pytest.mark.parametrize(
    "status,stderr",
    [
        (0, ""),
        (0, "Cuda compilation tools, release 13.0, V13."),
        (1, "Cuda compilation tools, release 13.0, V13.0.88"),
    ],
)
def test_a_missing_nvcc_release_does_not_cache_a_verdict(
    monkeypatch, tmp_path, nvcc, status, stderr
):
    nvcc.returncode, nvcc.stderr = status, stderr
    monkeypatch.setattr(runner, "_verdicts", tmp_path)
    verdicts = iter((True, False))
    monkeypatch.setattr(
        validators, "validate", lambda *_: validators.Verdict(next(verdicts))
    )
    assert not validators.version("nvcc")
    args = ("cuda", "probe", "compute", "main", "")
    assert runner._verdict(*args).accepted
    assert not runner._verdict(*args).accepted
    assert not list(tmp_path.iterdir())


def test_slang_reports_include_the_cuda_compiler_and_only_checked_optix_headers(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(optix.INCLUDE, str(tmp_path))
    for name in ("optix.h", "optix_device.h"):
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(validators, "version", lambda tool: f"{tool} v1")
    feature = Feature(
        "slang",
        "function",
        "GetTraversableChild",
        None,
        target="optix",
        stage="closest-hit",
    )
    source = Result(feature, "input", "supported", validator="slangc")
    data = report.build([source], ["slang"], ["input"])
    assert data["validators"]["nvcc"] == "nvcc v1"
    assert data["validators"]["optix-headers"] == "sha256:" + optix.fingerprint()
    unchecked = Result(feature, "input", "untested")
    assert (
        "optix-headers" not in report.build([unchecked], ["slang"], ["input"])[
            "validators"
        ]
    )
