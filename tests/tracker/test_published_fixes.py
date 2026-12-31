"""Resolve a report only while both its measurement and its publication are current."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tools.tracker import __main__ as cli
from tools.tracker import coverage_revisions
from tools.tracker.client import GitHub
from tools.tracker.model import MARKER, Scan, items_marker

COMMIT = "c" * 40
PUBLICATION = "f" * 40
OTHER = "0" * 40
ROWS = Scan("rows", [], ("refusal/",), commit=COMMIT, observed=frozenset({"a", "b"}))
PAIRS = Scan(
    "cells", [], ("matrix/wgsl/1",), commit=OTHER, observed=frozenset({"a", "b"})
)


def ticket(n, key="refusal/slang/input/x", **changes):
    return {
        "number": n,
        "id": n + 100,
        "title": "A missing function",
        "state": "open",
        "user": {"login": "github-actions[bot]"},
        "assignees": [],
        "comments": 0,
        "body": MARKER.format(key) + "\n" + items_marker(["a", "b"]),
        "labels": [{"name": "automated"}],
    } | changes


class Repo(GitHub):
    def __init__(self, *issues):
        super().__init__("o/r")
        self.refs = {"main": COMMIT, "coverage": PUBLICATION}
        self.before = list(issues)
        self.live = {i["number"]: i for i in issues}
        self.changes = []

    def _api(self, method, path, payload=None):
        assert method == "GET"
        if path.startswith("git/ref/heads/"):
            return {"object": {"sha": self.refs[path.split("/")[-1]]}}
        if path.startswith("issues?state=open"):
            return self.before
        if path.startswith("issues/"):
            return self.live[int(path.split("/")[1])]
        pytest.fail(path)

    def apply(self, action):
        self.changes.append(action)
        return action.number, action.number + 100


def run(repo, scans=(ROWS, PAIRS), apply=True, commit=COMMIT, publication=PUBLICATION):
    return coverage_revisions.close_fixed(
        scans, repo, commit, publication, passed=frozenset({"a", "b"}), apply=apply
    )


def test_only_the_section_measured_here_can_retire_reports():
    repo = Repo(ticket(1), ticket(2, "matrix/wgsl/1"))
    assert run(repo, apply=False) == 1
    assert repo.changes == []
    assert run(repo) == 1
    (action,) = repo.changes
    assert (action.number, action.kind, action.reason) == (1, "close", "completed")
    assert COMMIT in action.comment
    repo.refs["main"] = OTHER
    assert run(repo, commit=OTHER) == 1
    assert [a.number for a in repo.changes] == [1, 2]


@pytest.mark.parametrize("branch", ["main", "coverage"])
def test_a_new_publication_or_merge_blocks_the_next_write(branch):
    repo = Repo(ticket(1), ticket(2, "refusal/rust/output/y"))

    def apply(action):
        repo.changes.append(action)
        repo.refs[branch] = OTHER

    repo.apply = apply
    assert run(repo) == 1
    assert [a.number for a in repo.changes] == [1]
    assert run(repo) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"comments": 1},
        {"assignees": [{"login": "contributor"}]},
        {"locked": True},
        {"user": {"login": "contributor"}},
        {"id": 99},
        {"title": "Changed title"},
        {"body": MARKER.format("refusal/slang/input/x")},
        {"state": "closed"},
        {"labels": [{"name": "automated"}, {"name": "limitation"}]},
        {"sub_issues_summary": {"total": 1}},
    ],
)
def test_a_claim_or_edit_after_listing_is_respected(change):
    repo = Repo(ticket(1))
    repo.live[1] = ticket(1, **change)
    assert run(repo) == 0
    assert not repo.changes


def test_no_new_reports_duplicates_claims_or_incomplete_evidence():
    repo = Repo(
        ticket(1, comments=1), ticket(2, assignees=[{"login": "reader"}]), ticket(3)
    )
    assert run(repo) == 0
    for scan in [
        replace(ROWS, create_only=True),
        replace(ROWS, observed=frozenset({"a"})),
        replace(ROWS, unmeasured=frozenset({"b"})),
        replace(ROWS, commit=""),
    ]:
        assert run(Repo(ticket(5)), [scan]) == 0
    assert run(Repo(ticket(4, body=MARKER.format("refusal/slang/input/x")))) == 0
    assert run(Repo(ticket(6)), commit="") == 0
    assert run(Repo(ticket(7)), publication="") == 0
    assert not repo.changes


@pytest.mark.parametrize(
    "outcome",
    ["supported", "refused", "wrong", "untested", "unknown", "missing", "duplicate"],
)
def test_cli_requires_every_original_feature_to_pass(tmp_path, monkeypatch, outcome):
    from tools.coverage import pairs

    monkeypatch.setenv("GITHUB_SHA", COMMIT)
    monkeypatch.setattr(pairs, "keys", lambda rows: {})
    key = "refusal/slang/input/hlsl/undeclared-function"
    body = MARKER.format(key) + "\n" + items_marker(["slang/input/a", "slang/input/b"])
    repo = Repo(ticket(1, key, body=body))
    monkeypatch.setattr(cli, "GitHub", lambda _: repo)
    row = backend_row(
        "slang",
        "input",
        [feature_entry("a", "supported"), feature_entry("b", "supported")],
    )
    if outcome == "missing":
        row["features"].pop()
    elif outcome == "duplicate":
        row["features"].append(row["features"][1])
    else:
        row["features"][1]["outcome"] = outcome
    data = coverage_report(row) | {"commit": COMMIT}
    path = tmp_path / "coverage.json"
    path.write_text(json.dumps(data))
    assert (
        cli.main(
            [
                "--repository",
                "o/r",
                "coverage-fixes",
                str(path),
                "--publication",
                PUBLICATION,
                "--apply",
            ]
        )
        == 0
    )
    assert len(repo.changes) == int(outcome == "supported")


def test_carrying_a_matrix_cannot_supply_a_fresh_runtime_pass():
    feat = feature_entry("texture", "supported") | {"runtime": "device"}
    cell = {
        "source": "hlsl",
        "target": "wgsl",
        "executes": True,
        "runtime": "device",
        "executed": 1,
        "executions": {"device": 1},
        "features": [feat],
    }
    data = {
        "commit": COMMIT,
        "backends": [],
        "matrix": {"commit": OTHER},
        "pairs": [cell],
    }
    evidence = coverage_revisions.verified_results
    assert not evidence(data, COMMIT)
    assert evidence(data, OTHER) == {
        "hlsl/wgsl/texture",
        "runtime/device/hlsl/wgsl/texture",
    }
    cell["features"].append(feat.copy())
    assert not evidence(data, OTHER)
    cell["features"].pop()
    cell["executed"] = 0
    assert evidence(data, OTHER) == {"hlsl/wgsl/texture"}


def test_coverage_fixes_run_only_after_publication_and_the_revision_guard():
    workflow = Path(__file__).parents[2] / ".github/workflows/coverage.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    (step,) = (
        s for s in jobs["issues"]["steps"] if "coverage-fixes" in s.get("run", "")
    )
    script = step["run"]
    assert jobs["issues"]["needs"] == "publish"
    assert "github.ref == 'refs/heads/main'" in jobs["publish"]["if"]
    assert "needs.publish.outputs.revision" in step["env"]["REVISION"]
    assert script.index('if [ "$current" != "$REVISION" ]') < script.index(
        "coverage-fixes"
    )
    assert "coverage-fixes published/coverage.json" in script
    assert '--publication "$REVISION" --apply' in script
