"""How CI selects and isolates the issue tracker's measurements."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tools.coverage.github import GitHubError
from tools.tracker import __main__ as cli
from tools.tracker import artifacts, client

ROOT = Path(__file__).resolve().parents[2]


def test_failed_downloads_cannot_mix_commits_and_pushes_cannot_hide_a_schedule(
    tmp_path,
):
    requests = []
    attempts = []

    class Runs(client.GitHub):
        def _api(self, method, path, payload=None):
            requests.append((method, path))
            ids = [5, 3, 1] if "event=schedule" in path else [4, 2]
            return {
                "workflow_runs": [
                    {
                        "id": run,
                        "head_sha": f"sha{run}",
                        "conclusion": (
                            {5: "cancelled", 2: "failure"}.get(run, "success")
                        ),
                    }
                    for run in ids
                ]
            }

        def download(self, run, pattern, folder):
            attempts.append(run)
            assert pattern == "corpus-*"
            folder.mkdir()
            (folder / f"run-{run}").touch()
            if run != 3:
                (folder / "results.jsonl").write_text("{}\n")
            return run != 4

    artifacts.newest(artifacts.SOURCES[0], Runs("o/r"), tmp_path)
    assert requests == [
        (
            "GET",
            f"actions/workflows/corpus.yml/runs?event={event}&branch=main&status=completed&per_page=20",
        )
        for event in ("schedule", "workflow_dispatch")
    ]
    assert attempts == [4, 3, 2]
    corpus = tmp_path / "corpus"
    assert (corpus / "commit.txt").read_text().strip() == "sha2"
    assert {p.name for p in corpus.glob("run-*")} == {"run-2"}


def test_no_artifact_leaves_no_source_and_warns(tmp_path, capsys):
    class Missing(client.GitHub):
        def completed_runs(self, workflow, event, count):
            if event == "schedule":
                raise GitHubError("no answer")
            return []

    artifacts.newest(artifacts.SOURCES[1], Missing("o/r"), tmp_path)
    assert not list(tmp_path.iterdir())
    lines = capsys.readouterr().out
    assert "::warning::Could not list schedule runs of fuzz.yml" in lines
    assert "::warning::No usable summary.json" in lines


def test_conformance_needs_translated_results_even_if_a_reference_artifact_exists(
    tmp_path,
):
    events = []

    class Runs(client.GitHub):
        def completed_runs(self, workflow, event, count):
            events.append(event)
            return [{"id": len(events), "head_sha": event, "conclusion": "success"}]

        def download(self, run, pattern, folder):
            assert pattern == "conformance-ci-*"
            route = "translated" if run == 1 else "reference"
            profile = folder / "conformance-ci-linux-x86_64" / route
            profile.mkdir(parents=True)
            (profile / "results.jsonl").write_text("{}\n")
            return True

    source = next(s for s in artifacts.SOURCES if s.name == "conformance")
    artifacts.newest(source, Runs("o/r"), tmp_path)
    assert events == ["push", "schedule", "workflow_dispatch"]
    assert (tmp_path / "conformance/commit.txt").read_text().strip() == "push"


@pytest.mark.parametrize(
    "data",
    [
        "{",
        "{}",
        '{"backends": [null]}',
        '{"backends": [{"file": "features/glsl-input.json"}]}',
    ],
)
def test_a_bad_coverage_report_cannot_hide_a_fuzz_crash(tmp_path, capsys, data):
    coverage = tmp_path / "coverage.json"
    coverage.write_text(data)
    signature = "opencl|crash|TypeError|crosstl/backend/OpenCL/OpenCLParser.py:parse"
    summary = {
        "new": {signature: "case.cl"},
        "importers": {"opencl": {"newSignatures": [signature]}},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    args = [
        "file",
        "--coverage",
        str(coverage),
        "--fuzz",
        str(tmp_path),
        "--show",
        "fuzz",
    ]
    with pytest.raises((AttributeError, KeyError, OSError, ValueError)):
        cli.main(args)
    assert cli.main([*args, "--allow-partial"]) == 0
    output = capsys.readouterr().out
    assert "::warning::Skipped coverage measurements" in output
    assert f"OpenCL C importer crashes: {signature}" in output


@pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"), reason="Bash required"
)
@pytest.mark.parametrize("campaign", [True, False])
def test_a_missing_coverage_branch_does_not_block_the_plan(tmp_path, campaign):
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/issue-tracker.yml").read_text()
    )
    action = yaml.safe_load(
        (ROOT / ".github/actions/track-issues/action.yml").read_text()
    )
    fetch = next(
        step["run"]
        for step in workflow["jobs"]["measurements"]["steps"]
        if "run" in step
    )
    plan = action["runs"]["steps"][-1]["run"]
    # Run both shell steps without GitHub, with and without an artifact directory.
    if campaign:
        folder = tmp_path / "measured/fuzz/fuzz-findings"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text("{}")
        (folder.parent / "commit.txt").write_text("measured")
    stub = """
git() { return 1; }
python3() { echo 'no artifacts'; }
python() { echo "$*"; }
"""
    run = subprocess.run(
        ["bash", "-c", stub + fetch + "\n" + plan],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "GITHUB_REPOSITORY": "o/r",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "NEW": "25",
            "APPLY": "false",
        },
    )
    assert "::warning::Published coverage was unavailable" in run.stdout
    assert (tmp_path / "measured/sources.txt").is_file()
    changes = (tmp_path / "changes.txt").read_text()
    if campaign:
        assert f"--fuzz {tmp_path / 'measured/fuzz'} --new" in changes
    else:
        assert "--runs --conformance --new" in changes
        assert "--fuzz" not in changes
    for option in ("--coverage", "--corpus", "--apply"):
        assert option not in changes
    assert workflow["jobs"]["plan"]["permissions"]["issues"] == "read"
    assert "apply" not in workflow["jobs"]["plan"]["steps"][-1]["with"]
