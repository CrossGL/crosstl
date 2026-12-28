"""The REST calls and the command line."""

import argparse
import json

import pytest

from tools.coverage.github import GitHubError
from tools.tracker import __main__ as cli
from tools.tracker import client
from tools.tracker.model import MARKER, Action


class FakeGitHub(client.GitHub):
    PAUSE = 0.0

    def __init__(self, answers=None):
        super().__init__("o/r")
        self.answers = answers or {}
        self.calls = []

    def _api(self, method, path, payload=None):
        self.calls.append((method, path, payload))
        if method == "GET":
            return next(v for k, v in self.answers.items() if path.startswith(k))
        return {"number": 7, "id": 70}


def item(number, key="", **extra):
    body = MARKER.format(key) if key else "by a person"
    return {
        "number": number,
        "id": number * 10,
        "state": "open",
        "title": "t",
        "body": body,
        "labels": [{"name": "automated"}],
    } | extra


def test_managed_issues_come_from_every_label_and_the_newest_issues():
    github = FakeGitHub(
        {
            "issues?state=all&labels=automated": [item(1, "corpus/1"), item(2)],
            "issues?state=all&labels=coverage": [item(3, "tracking/wgsl/input")],
            "issues?state=all&labels=epic": [],
            "issues?state=all&sort=created": [
                item(1, "corpus/1"),
                item(4, "corpus/4"),
                item(5, "corpus/5", pull_request={}),
            ],
        }
    )
    assert sorted(issue.number for issue in github.managed()) == [1, 3, 4]


def test_an_issue_keeps_what_the_tracker_needs_to_know():
    found = client.issue_from(
        item(
            1,
            "corpus/1",
            state="closed",
            state_reason="not_planned",
            milestone={"title": "Real programs"},
            parent_issue_url="https://api.github.com/repos/o/r/issues/9",
            sub_issues_summary={"total": 4},
        )
    )
    assert (found.reason, found.milestone, found.has_parent, found.children) == (
        "not_planned",
        "Real programs",
        True,
        4,
    )
    assert client.issue_from(item(1, state_reason="reopened")).reason == ""


def test_duplicate_close_uses_the_database_id_before_commenting():
    github = FakeGitHub()
    action = Action(
        "close",
        "run/nightly/matrix/abc",
        5,
        reason="duplicate",
        comment="Duplicate of #3.",
        duplicate_of=(3, 300),
    )
    github.apply(action)
    assert github.calls == [
        (
            "PATCH",
            "issues/5",
            {
                "state": "closed",
                "state_reason": "duplicate",
                "duplicate_issue_id": 300,
            },
        ),
        ("POST", "issues/5/comments", {"body": "Duplicate of #3."}),
    ]


def test_missing_duplicate_id_leaves_the_ticket_untouched():
    github = FakeGitHub()
    with pytest.raises(ValueError, match="issue ID"):
        github.apply(Action("close", "k", 5, reason="duplicate", comment="why"))
    assert not github.calls


def test_each_action_becomes_the_calls_it_names():
    github = FakeGitHub({"milestones": [{"title": "Real programs", "number": 3}]})
    create = Action(
        "create", "k", title="t", body="b", labels=("x",), milestone="Real programs"
    )
    assert github.apply(create) == (7, 70)
    github.apply(Action("close", "k", 5, "t", comment="why", reason="completed"))
    github.apply(Action("edit", "k", 5, "t", "b", ("x",)))
    github.link(9, 70)
    assert [call for call in github.calls if call[0] != "GET"] == [
        (
            "POST",
            "issues",
            {"title": "t", "body": "b", "labels": ["x"], "milestone": 3},
        ),
        ("POST", "issues/5/comments", {"body": "why"}),
        ("PATCH", "issues/5", {"state": "closed", "state_reason": "completed"}),
        ("PATCH", "issues/5", {"title": "t", "body": "b"}),
        ("POST", "issues/5/labels", {"labels": ["x"]}),
        ("POST", "issues/9/sub_issues", {"sub_issue_id": 70}),
    ]


@pytest.mark.parametrize(
    "message",
    [
        "gh: Server Error (HTTP 502)",
        "gh: Too Many Requests (HTTP 429)",
        "stream error: stream ID 1; CANCEL; received",
    ],
)
def test_a_read_is_tried_again_after_a_server_error_and_a_write_is_not(
    monkeypatch, message
):
    monkeypatch.setattr(client, "RETRIES", (0, 0))
    answers = []

    def answer(self, method, path, payload=None):
        answers.append(method)
        if len(answers) < 3:
            raise GitHubError(f"gh api GET x: {message}")
        return []

    monkeypatch.setattr(client.CoverageGitHub, "_api", answer)
    github = client.GitHub("o/r")
    assert github._api("GET", "x") == []
    assert answers == ["GET"] * 3
    answers.clear()
    with pytest.raises(GitHubError):
        github._api("POST", "x")
    assert answers == ["POST"]


def _job(number, **changes):
    return {
        "id": number,
        "name": "Native parity",
        "status": "completed",
        "conclusion": "success",
        **changes,
    }


def test_jobs_are_read_past_the_first_page():
    class Paged(FakeGitHub):
        def _api(self, method, path, payload=None):
            page = int(path.rsplit("=", 1)[1])
            start = 50 * (page - 1)
            jobs = [_job(i + 1) for i in range(start, min(120, start + 50))]
            return {"total_count": 120, "jobs": jobs}

    assert [job["id"] for job in Paged().jobs(1)] == list(range(1, 121))


@pytest.mark.parametrize(
    "last",
    [
        None,
        {"total_count": 51, "jobs": []},
        {"total_count": 51, "jobs": [_job(50)]},
        {"total_count": 51, "jobs": [None]},
        {"total_count": 51, "jobs": [_job(51, name="")]},
        {"total_count": 51, "jobs": [_job(51), _job(52)]},
        {"total_count": 51, "jobs": [_job(51, status="in_progress", conclusion=None)]},
        {"total_count": 51, "jobs": [_job(51, run_id=9)]},
        {"total_count": 52, "jobs": [_job(51), _job(52)]},
        {"total_count": 50, "jobs": []},
        {"jobs": [_job(51)]},
    ],
)
def test_incomplete_job_pages_cannot_close_a_scheduled_report(last):
    first = {"total_count": 51, "jobs": [_job(i + 1) for i in range(50)]}
    path = "actions/runs/1/jobs?filter=latest&per_page=50&page="
    github = FakeGitHub({path + "1": first, path + "2": last})
    with pytest.raises(GitHubError, match="run 1"):
        github.jobs(1)


def test_a_workflow_that_cannot_be_read_does_not_stop_the_others(
    monkeypatch, tmp_path, capsys
):
    folder = tmp_path / ".github/workflows"
    folder.mkdir(parents=True)
    for name in ("broken", "nightly"):
        (folder / f"{name}.yml").write_text(
            f"name: {name}\non:\n  schedule:\n    - cron: '0 0 * * *'\n"
        )
    monkeypatch.chdir(tmp_path)

    class Runs(FakeGitHub):
        def scheduled_runs(self, workflow, count):
            if workflow == "broken.yml":
                raise GitHubError("no answer")
            return [{"id": n, "conclusion": "failure"} for n in range(2)]

        def jobs(self, run):
            return [{"name": "Parity", "conclusion": "failure"}]

    args = argparse.Namespace(
        coverage="",
        corpus="",
        conformance=False,
        demo=None,
        fuzz="",
        runs=True,
        repository="o/r",
    )
    (scan,) = cli._scans(args, Runs({}))
    assert [found.key.split("/")[1] for found in scan.findings] == ["nightly"]
    assert "::warning::broken.yml was not checked: no answer" in capsys.readouterr().out


def test_nothing_is_written_without_apply(monkeypatch, tmp_path, capsys):
    github = FakeGitHub(
        {
            "issues?state=all&labels=automated": [item(1, "corpus/gone")],
            "issues?": [],
            "milestones": [],
        }
    )
    monkeypatch.setattr(cli, "GitHub", lambda repository: github)
    results = tmp_path / "results.jsonl"
    record = {
        "cell": "candle-cuda:x|hlsl",
        "slice": "candle-cuda",
        "unit": "x",
        "language": "cuda",
        "target": "hlsl",
        "feasibility": "feasible",
        "outcome": "refused",
        "message": "no",
        "diagnosticCode": "project.translate.x",
        "seconds": 1,
    }
    results.write_text(json.dumps(record) + "\n")
    assert cli.main(["file", "--corpus", str(results)]) == 0
    assert cli.main(["organise"]) == 0
    assert {method for method, _, _ in github.calls} == {"GET"}
    out = capsys.readouterr().out
    assert "create    new     Real CUDA programs to HLSL: no" in out
    assert "milestone Every feature" in out
