"""A Metal matrix starting before the matching Linux publication can still use its inputs."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tools.coverage import (
    constructs,
    features,
    lowering,
    pairs,
    report,
    runner,
    spirv_fallback,
    spirv_receipt,
    validators,
)
from tools.coverage.model import Result

from .construct_grammar import construct_feature

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/coverage.yml"
INPUTS = [
    construct_feature("spirv", name) for name in ("default-argument", "pointer-local")
]
ASSEMBLY = 'OpEntryPoint GLCompute %main "main"\n'
REVISION = "a" * 40


def _catalog(language, **kwargs):
    assert language == "spirv"
    return INPUTS


@pytest.fixture
def receipt(tmp_path, monkeypatch):
    path = tmp_path / "spirv-inputs.json"
    for key, value in (("SHA", REVISION), ("RUN_ID", "1234"), ("RUN_ATTEMPT", "2")):
        monkeypatch.setenv("GITHUB_" + key, value)
    monkeypatch.setenv(spirv_receipt.RECEIPT, str(path))
    monkeypatch.setattr(report, "_commit", lambda: REVISION)
    monkeypatch.setattr(features, "load", _catalog)
    monkeypatch.setattr(validators, "version", lambda tool: tool + " 1")
    monkeypatch.setattr(validators, "missing", lambda *args: "")
    monkeypatch.setattr(validators, "validate", lambda *args: validators.Verdict(True))
    monkeypatch.setattr(lowering, "can_lower", lambda language: language == "glsl")

    def check(jobs, workers):
        assert workers == 1 and jobs == [(f, "input", "spirv") for f in INPUTS]
        return [
            Result(f, "input", "supported", sources=(ASSEMBLY, "round trip"))
            for f in INPUTS
        ]

    monkeypatch.setattr(runner, "run", check)
    spirv_receipt.write(path)
    return path


def test_new_assembly_only_replaces_an_old_source_for_supported_metal_cells(
    receipt, monkeypatch
):
    staged = spirv_receipt.read(_catalog)
    assert staged.keys() == {f.key for f in INPUTS}
    feature = INPUTS[0]
    partner = construct_feature("metal", feature.name)
    backend = report.build(
        [
            Result(feature, "input", "supported"),
            Result(
                partner, "output", "supported", semantic=constructs.semantic_id(partner)
            ),
        ],
        ["spirv", "metal"],
        ["input", "output"],
    )
    rows = [b for b in backend["backends"] if b["features"]]
    row = next(b for b in rows if b["language"] == "spirv")["features"][0]
    row["native_spirv"] = {"assembly": "older", "sha256": "0" * 64}

    def plan(inputs):
        return pairs.plan(
            rows,
            ["metal"],
            lambda lang: INPUTS if lang == "spirv" else [partner],
            staged=inputs,
            versions=backend["validators"],
        )

    assert plan({}).jobs[0][-1][0] == row["native_spirv"]
    [job] = plan(staged).jobs
    assert spirv_fallback.recover(feature, *job[-1]).source == ASSEMBLY
    monkeypatch.setattr(lowering, "can_lower", lambda language: language == "hlsl")
    assert not spirv_fallback.recover(feature, *job[-1])
    assert spirv_receipt.read(_catalog) == staged
    row["outcome"] = "untested"
    skipped = plan(staged)
    assert not skipped.jobs and skipped.results[0].outcome == "untested"


@pytest.mark.parametrize(
    "damage",
    [
        "run",
        "attempt",
        "revision",
        "checkout",
        "absent",
        "partial",
        "oversized",
        "duplicate",
        "extra",
        "missing",
        "compiler",
        "invalid",
        "assembly",
        "digest",
    ],
)
def test_unverified_batch_supplies_no_inputs(receipt, monkeypatch, damage):
    data = json.loads(receipt.read_text())
    modules = data["modules"]
    key = INPUTS[-1].key
    if damage in ("run", "attempt", "revision"):
        data["identity"][("run", "attempt", "revision").index(damage)] = (
            "1" if damage != "revision" else "b" * 40
        )
    elif damage == "checkout":
        monkeypatch.setattr(report, "_commit", lambda: "c" * 40)
    elif damage == "extra":
        modules["other"] = modules[key]
    elif damage == "missing":
        del modules[key]
    elif damage == "compiler":
        data["versions"]["dxc"] = "other version"
    elif damage == "assembly":
        modules[key]["assembly"] += "; changed"
    elif damage == "digest":
        modules[key]["sha256"] = "a" * 64
    elif damage == "invalid":
        verdicts = iter([True, False])
        monkeypatch.setattr(
            validators, "validate", lambda *args: validators.Verdict(next(verdicts))
        )
    raw = json.dumps(data)
    if damage == "partial":
        raw = raw[:-1]
    elif damage == "oversized":
        raw += " " * spirv_receipt._LIMIT
    elif damage == "duplicate":
        raw = '{"identity": [], ' + raw[1:]
    receipt.write_text(raw)
    if damage == "absent":
        receipt.unlink()
    assert not spirv_receipt.read(_catalog)


def test_incomplete_linux_row_cannot_yield_a_transfer(receipt, monkeypatch, capsys):
    receipt.unlink()
    monkeypatch.setattr(
        runner,
        "run",
        lambda jobs, workers: [
            Result(INPUTS[0], "input", "supported", sources=(ASSEMBLY, "round trip")),
            Result(INPUTS[1], "input", "wrong", sources=(ASSEMBLY, "round trip")),
        ],
    )
    spirv_receipt.write(receipt)
    assert not receipt.exists()
    assert "Incomplete Linux SPIR-V inputs" in capsys.readouterr().out


def _jobs():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def test_only_the_current_matrix_attempt_transfers_inputs_before_the_slow_rows():
    jobs = _jobs()
    linux, metal = (jobs[leg]["steps"] for leg in ("linux", "metal"))
    upload = next(s for s in linux if s.get("name") == "Share SPIR-V inputs with Metal")
    stage = linux[linux.index(upload) - 1]
    assert "python -m tools.coverage.spirv_receipt" in stage["run"]
    assert linux[linux.index(upload) + 1]["name"] == "Measure coverage"
    assert upload["uses"] == "actions/upload-artifact@v7"
    name = (
        "metal-spirv-${{ github.run_id }}-${{ github.run_attempt }}-${{ github.sha }}"
    )
    assert upload["with"]["name"] == name
    checks = {s["id"]: s for s in metal if "id" in s}
    measure = next(
        s for s in metal if s.get("name") == "Measure the translation matrix"
    )
    assert all(
        step["if"] == measure["if"]
        for step in (stage, upload, checks["spirv_first"], checks["spirv_wait"])
    )
    for key, folder in (("spirv_first", "first"), ("spirv_retry", "retry")):
        step = checks[key]
        assert step["uses"] == "actions/download-artifact@v8"
        assert step["with"] == {
            "name": name,
            "path": "${{ runner.temp }}/spirv-" + folder,
        }
        assert step["timeout-minutes"] == 1 and step["continue-on-error"]
        assert metal.index(step) < metal.index(measure)
    assert checks["spirv_retry"]["if"] == "steps.spirv_wait.outputs.retry == 'true'"
    # Even after an early upload, neither a failed nor a cancelled producer may publish.
    guard = jobs["report"]["if"]
    assert "needs.linux.result == 'success'" in guard
    for outcome in ("failure", "cancelled"):
        assert f"!contains(needs.*.result, '{outcome}')" in guard


@pytest.mark.skipif(os.name == "nt", reason="The Metal transfer runs in Bash on macOS")
@pytest.mark.parametrize(
    ("first", "second", "chosen"),
    [
        ("success", None, "first"),
        ("absent", "success", "retry"),
        ("failure", "success", "retry"),
        ("failure", "failure", None),
        ("failure", "cancelled", None),
        ("absent", "absent", None),
    ],
)
def test_metal_can_start_before_or_without_the_linux_inputs(
    tmp_path, first, second, chosen
):
    steps = _jobs()["metal"]["steps"]
    env, output = tmp_path / "env", tmp_path / "outputs"
    for folder, outcome in (("first", first), ("retry", second)):
        if not outcome:
            continue
        path = tmp_path / ("spirv-" + folder) / "spirv-inputs.json"
        if outcome != "absent":
            # A timed-out download can leave bytes behind.
            path.parent.mkdir()
            path.write_text("transferred bytes")
        key = "spirv_" + folder
        step = steps[next(i for i, s in enumerate(steps) if s.get("id") == key) + 1]
        assert step["env"] == {folder.upper(): "${{ steps." + key + ".outcome }}"}
        subprocess.run(
            ["bash", "-ec", 'sleep() { test "$1" = 60; }\n' + step["run"]],
            env={
                "RUNNER_TEMP": str(tmp_path),
                "GITHUB_ENV": str(env),
                "GITHUB_OUTPUT": str(output),
                folder.upper(): "success" if outcome == "absent" else outcome,
            },
            check=True,
            timeout=10,
        )
        if folder == "first" and second:
            assert not env.exists() and output.read_text() == "retry=true\n"
    if chosen:
        assert (
            env.read_text().strip()
            == f"{spirv_receipt.RECEIPT}={tmp_path}/spirv-{chosen}/spirv-inputs.json"
        )
    else:
        assert not env.exists()
