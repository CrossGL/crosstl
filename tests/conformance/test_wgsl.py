"""WGSL checks are additional compile-only observations outside the device scoreboard."""

import json
from pathlib import Path

import pytest

from tools.coverage import tint

from . import runner, wgsl
from .process import CommandResult

ARGS = ["--targets", "wgsl", "--runtimes", "none", "--cases", "h_matrix_orientation"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--runtimes", "available"],
        ["--targets", "wgsl,spirv"],
        ["--configs", "relaxed"],
        ["--reference"],
        ["--heldout-per-family", "1"],
        ["--cases", "h_wave_sum"],
        ["--baseline", "board.json"],
    ],
)
def test_wgsl_requires_an_explicit_translation_only_profile(tmp_path, extra):
    assert "wgsl" not in runner.TARGETS
    with pytest.raises(SystemExit) as exc:
        runner.main([*ARGS, *extra, "--output", str(tmp_path / "translated")])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "naga,tint_available,expected",
    [
        ("accepted", True, "compiled-only"),
        ("rejected", True, "harness-error"),
        ("timeout", True, "timeout"),
        ("unavailable", True, "unavailable"),
        ("accepted", False, "unavailable"),
    ],
)
def test_wgsl_checks_the_exact_same_bytes_or_stays_unmeasured(
    tmp_path, monkeypatch, naga, tint_available, expected
):
    checks = []
    source = b"@compute @workgroup_size(1) fn main() {}\n"

    def translated(job, *args):
        assert job["target"] == "wgsl" and job["language"] == "hlsl"
        Path(job["artifact"]).write_bytes(source)
        return {"status": "translated"}

    def check(command):
        assert Path(command[-1]).read_bytes() == source
        checks.append(command)
        status = naga if command[0] == "naga" else "accepted"
        return CommandResult(
            tuple(map(str, command)), status, int(status != "accepted"), ""
        )

    monkeypatch.setattr(runner, "isolated", translated)
    monkeypatch.setattr(
        tint,
        "command",
        lambda: ("node", str(tint.SCRIPT), "/npm/webgpu") if tint_available else (),
    )
    monkeypatch.setattr(wgsl, "run", check)
    out = tmp_path / "translated"
    assert runner.main([*ARGS, "--output", str(out)]) == int(
        expected != "compiled-only"
    )
    record = json.loads((out / "results.jsonl").read_text())
    assert record["artifactSHA256"] == runner.digest(source)
    assert record["outcome"] == expected and record["runtime"].startswith(
        "compile-only@"
    )
    assert "execution" not in record and "outputSHA256" not in record
    if tint_available:
        assert len(checks) == 2 and checks[0][-1] == checks[1][-1]
    else:
        assert checks == []
