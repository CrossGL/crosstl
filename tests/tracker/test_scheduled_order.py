"""An unfinished schedule may break a tie but cannot supply a tracker verdict."""

from copy import deepcopy
from dataclasses import replace

import pytest

from tools.tracker import engine
from tools.tracker.client import GitHub, GitHubError
from tools.tracker.model import Scan
from tools.tracker.sources import runs


def schedule(number):
    return dict(
        id=number,
        run_number=number,
        run_attempt=1,
        workflow_id=7,
        path=".github/workflows/nightly.yml",
        event="schedule",
        status="completed",
        conclusion="failure",
        head_branch="main",
        head_sha=str(number) * 40,
        repository={"full_name": "o/r"},
        head_repository={"full_name": "o/r"},
        created_at=f"2026-12-0{number}T01:00:00Z",
    )


def failed(run, name, number):
    return dict(
        id=10 * run + number,
        name=name,
        run_id=run,
        run_attempt=1,
        head_branch="main",
        head_sha=str(run) * 40,
        status="completed",
        conclusion="failure",
        steps=[dict(name="Check parity", status="completed", conclusion="failure")],
    )


@pytest.fixture
def history(tmp_path):
    workflow = tmp_path / "nightly.yml"
    workflow.write_text("name: Nightly\n")
    past = [schedule(2), schedule(1)]
    names = sorted(["Linux", "Windows"], key=lambda n: runs._key(workflow, n))
    jobs = {i: [failed(i, name, j) for j, name in enumerate(names)] for i in (2, 1)}
    active = dict(schedule(3), status="in_progress", conclusion=None)
    return workflow, past, jobs, (active, [failed(3, names[1], 1)])


def scan(history, read=None):
    workflow, past, jobs, _ = history
    (result,) = runs.scan(
        [workflow], lambda name, count: past, jobs.__getitem__, "o/r", active=read
    )
    return result


def test_only_the_order_within_the_workflow_changes(history):
    before = scan(history)
    active, jobs = history[-1]
    jobs.append(failed(3, "New failure", 2))
    after = scan(history, lambda *_: (active, jobs))
    ordinary, waiting = engine.plan([before], [], new=1)
    preferred, remaining = engine.plan([after], [], new=1)
    assert waiting == remaining == 1
    assert preferred[0].key != ordinary[0].key
    assert preferred[0].key == runs._key(history[0], jobs[0]["name"])
    assert (
        replace(after, findings=[replace(f, order_prefix="") for f in after.findings])
        == before
    )
    all_before, _ = engine.plan([before], [], new=2)
    all_after, _ = engine.plan([after], [], new=2)
    assert all_before == all_after[::-1]

    first = before.findings[0]
    controls = Scan(
        "controls",
        [
            replace(first, key="run/aaa/check"),
            replace(first, key="conformance/failure", direct_evidence=True),
        ],
    )
    assert [a.key for a in engine.plan([after, controls], [], new=2)[0]] == [
        "conformance/failure",
        "run/aaa/check",
    ]


def test_every_member_of_a_matrix_report_must_match(history, monkeypatch):
    _, _, jobs, (active, current) = history
    for run, batch in jobs.items():
        batch.append(failed(run, "Other job", 3))
    monkeypatch.setattr(
        runs,
        "_shards",
        lambda path: {(job, ""): ("grid", "tile") for job in ("Linux", "Windows")},
    )
    ordinary = scan(history)
    assert scan(history, lambda *_: (active, current)) == ordinary
    other = next(j for j in jobs[1] if j["name"] != current[0]["name"])
    current.append(failed(3, other["name"], 2))
    ordered = scan(history, lambda *_: (active, current))
    assert len(ordered.findings) == 2
    assert [f.order_prefix for f in ordered.findings if "/matrix/" in f.key] == [
        "run/nightly/"
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"repository": {"full_name": "o/fork"}},
        {"head_repository": {"full_name": "o/fork"}},
        {"event": "push"},
        {"path": ".github/workflows/other.yml"},
        {"head_branch": "topic"},
        {"workflow_id": 123},
        {"id": 1},
        {"run_number": 1},
        {"created_at": "2026-11-01T00:00:00Z"},
        {"status": "completed", "conclusion": "cancelled"},
        {"run_attempt": 2},
        {"head_sha": ""},
    ],
)
def test_only_a_new_first_attempt_on_the_same_schedule_can_break_a_tie(history, change):
    active, jobs = history[-1]
    assert scan(history, lambda *_: (dict(active, **change), jobs)) == scan(history)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "skipped",
        "cancelled",
        "other step",
        "duplicate job",
        "duplicate step",
        "rerun",
        "timeout",
        "wrong run",
        "wrong sha",
        "historical ambiguity",
        "unavailable",
    ],
)
def test_inconclusive_jobs_leave_the_existing_order_untouched(history, case):
    active, jobs = history[-1]
    job = jobs[0]
    step = job["steps"][0]
    if case == "missing":
        jobs.clear()
    elif case in ("skipped", "cancelled"):
        step["conclusion"] = case
    elif case == "other step":
        step["name"] = "Provision runner"
    elif case == "duplicate job":
        jobs.append(dict(job, id=99))
    elif case == "duplicate step":
        job["steps"].append(dict(step, conclusion="success"))
    elif case == "rerun":
        job["run_attempt"] = 2
    elif case == "timeout":
        job["conclusion"] = "timed_out"
    elif case == "wrong run":
        job["run_id"] = 2
    elif case == "wrong sha":
        job["head_sha"] = "a" * 40
    elif case == "historical ambiguity":
        history[2][1][1]["steps"].append(dict(step, conclusion="success"))

    def read(*_):
        if case == "unavailable":
            raise GitHubError("unavailable")
        return active, jobs

    assert scan(history, read) == scan(history)


def test_no_additional_read_without_a_tie(history):
    for jobs in history[2].values():
        jobs.pop()
    assert scan(history, lambda *_: pytest.fail("unnecessary read")) == scan(history)


@pytest.mark.parametrize(
    "finish", ["same", "superseded", "rerun", "cancelled", "over budget"]
)
def test_optional_read_is_bounded_and_rechecks_the_head(history, monkeypatch, finish):
    _, past, _, (active, jobs) = history
    again = deepcopy(active)
    if finish == "superseded":
        again["id"] = 4
    if finish == "rerun":
        again["run_attempt"] = 2
    if finish == "cancelled":
        again.update(status="completed", conclusion="cancelled")
    pending = dict(failed(3, "Pending", 9), status="queued", conclusion=None, steps=[])
    count = 1001 if finish == "over budget" else 2
    answers = iter([active, again])
    calls = []

    def get(method, path):
        assert method == "GET"
        calls.append(path)
        if path.startswith("actions/workflows/nightly.yml"):
            assert "event=schedule&branch=main&per_page=2" in path
            return {"workflow_runs": [next(answers), past[0]]}
        assert path == "actions/runs/3/jobs?filter=latest&per_page=50&page=1"
        return {"total_count": count, "jobs": jobs + [pending]}

    client = GitHub("o/r")
    monkeypatch.setattr(client, "_api", get)
    if finish == "over budget":
        with pytest.raises(GitHubError):
            client.active_schedule("nightly.yml", 2)
        assert len(calls) == 2
    else:
        data = client.active_schedule("nightly.yml", 2)
        assert data == ((active, jobs + [pending]) if finish == "same" else None)
        assert len(calls) == 3
