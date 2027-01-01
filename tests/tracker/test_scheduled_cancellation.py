"""A cancelled matrix leg can leave a gap between two measured failures."""

from dataclasses import replace

import pytest

from tools.coverage.github import GitHubError
from tools.tracker import engine
from tools.tracker.model import items_of
from tools.tracker.sources import runs


@pytest.fixture
def scheduled(tmp_path):
    workflow = tmp_path / "nightly.yml"
    workflow.write_text("name: Nightly\n")
    history, batches = [], {}
    for number, conclusion in ((3, "failure"), (2, "cancelled"), (1, "failure")):
        run = dict(
            id=number,
            workflow_id=7,
            run_attempt=1,
            head_branch="main",
            head_sha=str(number) * 40,
            status="completed",
            event="schedule",
            path=".github/workflows/nightly.yml",
            conclusion="failure",
        )
        history.append(run)
        step = dict(
            name="Check corpus",
            number=10 if number == 1 else 11,
            status="completed",
            conclusion=conclusion,
        )
        batches[number] = [
            dict(
                name="Linux",
                id=100 + number,
                run_id=number,
                run_attempt=1,
                head_branch="main",
                head_sha=run["head_sha"],
                status="completed",
                conclusion=conclusion,
                steps=[step],
            )
        ]
    return workflow, history, batches


def scan(scheduled, read=None):
    workflow, history, batches = scheduled
    (result,) = runs.scan(
        [workflow], lambda name, count: history, read or batches.__getitem__, "o/r"
    )
    return result


def test_skip_one_cancelled_attempt_without_counting_it_as_a_failure(scheduled):
    workflow, history, batches = scheduled
    (existing,) = scan((workflow, history[::2], batches)).findings
    requested = []

    def read(run):
        requested.append(run)
        return batches[run]

    result = scan(scheduled, read)
    assert requested == [3, 2, 1]
    (finding,) = result.findings
    assert finding.key == existing.key
    assert items_of(finding.body) == items_of(existing.body)
    assert "cancelled" in finding.body
    assert "/runs/3/job/103#step:11:1" in finding.body
    assert result.commit == history[0]["head_sha"]
    assert not result.observed
    (create,) = engine.plan([result], [])[0]
    (opened,) = engine.applied([], [(create, 10, 10)])
    assert engine.plan([result], [opened]) == ([], 0)
    (action,) = engine.plan([result], [replace(opened, state="closed")])[0]
    assert (action.kind, action.number) == ("reopen", 10)
    assert engine.plan([result], [], new=0) == ([], 1)


@pytest.mark.parametrize("count", [1, 2])
def test_later_cancelled_workflows_leave_an_interrupted_streak_visible(
    scheduled, count
):
    _, history, batches = scheduled
    original = scan(scheduled)
    for number in range(4, 4 + count):
        history.insert(0, dict(history[0], id=number, conclusion="cancelled"))
    requested = []

    def read(number):
        requested.append(number)
        return batches[number]

    current = scan(scheduled, read)
    assert requested == [3, 2, 1]
    assert current == original
    (create,) = engine.plan([current], [])[0]
    existing = engine.applied([], [(create, 10, 10)])
    assert engine.plan([current], existing) == ([], 0)


@pytest.mark.parametrize("between", [1, 2])
def test_a_second_interruption_between_failures_still_breaks_the_streak(
    scheduled, between
):
    _, history, _ = scheduled
    history.insert(between, dict(history[0], id=4, conclusion="cancelled"))
    history.insert(0, dict(history[0], id=5, conclusion="cancelled"))
    assert not scan(scheduled).findings


def test_a_passing_step_after_a_cancelled_workflow_recovers_the_report(scheduled):
    _, history, batches = scheduled
    (action,) = engine.plan([scan(scheduled)], [])[0]
    existing = engine.applied([], [(action, 10, 10)])
    history.insert(0, dict(history[0], id=4, conclusion="cancelled"))
    history.insert(0, dict(history[0], id=5, conclusion="success"))
    step = dict(batches[3][0]["steps"][0], conclusion="skipped")
    batches[5] = [
        dict(batches[3][0], id=105, run_id=5, conclusion="success", steps=[step])
    ]
    assert engine.plan([scan(scheduled)], existing) == ([], 0)
    step["conclusion"] = "success"
    (close,) = engine.plan([scan(scheduled)], existing)[0]
    assert (close.kind, close.number) == ("close", 10)


@pytest.mark.parametrize(
    "change",
    [
        {"head_branch": "other"},
        {"event": "workflow_dispatch"},
        {"workflow_id": 8},
        {"path": ".github/workflows/other.yml"},
        {"status": "in_progress"},
        {"conclusion": "success"},
        {"run_attempt": 2},
        {"head_sha": ""},
    ],
)
def test_do_not_cross_workflows_or_attempts(scheduled, change):
    _, history, _ = scheduled
    history[1].update(change)
    assert not scan(scheduled).findings


@pytest.mark.parametrize(
    "change",
    [
        {"name": "Renamed"},
        {"conclusion": "success"},
        {"conclusion": "skipped"},
        {"conclusion": "neutral"},
        {"head_branch": "other"},
        {"head_sha": "a" * 40},
        {"run_attempt": 2},
        {"run_id": 8},
        {"steps": []},
        {"steps": [dict(name="Different", conclusion="cancelled", status="completed")]},
    ],
)
def test_missing_or_mismatched_cancelled_job_cannot_fill_the_gap(scheduled, change):
    _, _, batches = scheduled
    batches[2][0].update(change)
    del batches[1]  # An earlier read is unnecessary without a matching interruption.
    assert not scan(scheduled).findings


@pytest.mark.parametrize("number", [1, 2, 3])
@pytest.mark.parametrize(
    "change", ["absent", "duplicate", "duplicate step", "renamed step"]
)
def test_job_and_step_must_be_identified_in_each_run(scheduled, number, change):
    _, _, batches = scheduled
    job = batches[number][0]
    if change == "absent":
        batches[number] = []
    elif change == "duplicate":
        batches[number].append(dict(job, id=999))
    elif change == "duplicate step":
        job["steps"].append(dict(job["steps"][0], conclusion="success"))
    else:
        job["steps"][0]["name"] = "Other"
    assert not scan(scheduled).findings


@pytest.mark.parametrize("number", [1, 3])
@pytest.mark.parametrize("state", ["success", "cancelled", "skipped"])
def test_neither_success_nor_a_second_cancellation_proves_failure(
    scheduled, number, state
):
    _, _, batches = scheduled
    batches[number][0]["conclusion"] = state
    batches[number][0]["steps"][0]["conclusion"] = state
    assert not scan(scheduled).findings


def test_regular_failures_survive_an_unavailable_older_run(scheduled, capsys):
    _, _, batches = scheduled
    for number in (3, 2):
        batches[number].append(
            dict(
                name="Metal",
                conclusion="failure",
                steps=[dict(name="Run", conclusion="failure")],
            )
        )

    def read(number):
        if number == 1:
            raise GitHubError("Unavailable")
        return batches[number]

    (finding,) = scan(scheduled, read).findings
    assert "Metal" in finding.title
    assert "::warning::" in capsys.readouterr().out


def test_do_not_search_beyond_the_single_interruption(scheduled):
    _, history, batches = scheduled
    history.append(dict(history[-1], id=10))
    batches[1][0]["conclusion"] = "cancelled"
    batches[1][0]["steps"][0]["conclusion"] = "cancelled"
    requested = []

    def read(number):
        requested.append(number)
        return batches[number]

    assert not scan(scheduled, read).findings
    assert requested == [3, 2, 1]


def test_cancellation_cannot_recover_an_interrupted_report(scheduled):
    _, history, batches = scheduled
    (action,) = engine.plan([scan(scheduled)], [])[0]
    existing = engine.applied([], [(action, 10, 10)])
    history.pop(0)
    assert engine.plan([scan(scheduled)], existing) == ([], 0)
    batches[2][0]["conclusion"] = "success"
    batches[2][0]["steps"][0]["conclusion"] = "skipped"
    assert engine.plan([scan(scheduled)], existing) == ([], 0)
    batches[2][0]["steps"][0]["conclusion"] = "success"
    (close,) = engine.plan([scan(scheduled)], existing)[0]
    assert (close.kind, close.number) == ("close", 10)


def test_matrix_mixes_consecutive_and_interrupted_failures_once(scheduled):
    workflow, _, batches = scheduled
    workflow.write_text("""name: Nightly
jobs:
  validate:
    name: Corpus (${{ matrix.os }}, ${{ matrix.group }})
    strategy:
      matrix:
        os: [linux]
        group: [shard-0, shard-1]
""")
    for jobs in batches.values():
        jobs[0]["name"] = "Corpus (linux, shard-0)"
        jobs.append(
            dict(
                name="Corpus (linux, shard-1)",
                conclusion="failure",
                steps=[dict(name="Check corpus", conclusion="failure")],
            )
        )
    (finding,) = scan(scheduled).findings
    assert "/matrix/" in finding.key
    assert "cancelled" in finding.body
    assert len(items_of(finding.body)) == 2
    assert "shard-0" in finding.body and "shard-1" in finding.body
