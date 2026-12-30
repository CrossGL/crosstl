"""Whole-file and sampled kernel observations have independent lifetimes."""

import json
from copy import deepcopy

import pytest

from tools.tracker import __main__ as cli
from tools.tracker import engine
from tools.tracker.model import items_of

from .test_corpus_issues import changes, findings, issued
from .test_sources import MANIFEST, cell


def record(
    outcome, message="", *, entries=("k0", "k4", "k8"), source="a", total=9, **options
):
    selected = outcome not in {"translator-error", "refused", "worker-crash", "timeout"}
    return cell(
        "a.cu",
        "hlsl",
        outcome,
        message,
        sample={
            "count": len(entries),
            "sha256": source * 64,
            "entries": list(entries) if selected else [],
        },
        kernels=total if selected else None,
        commands=[f"checker {name}" for name in entries] if selected else [],
        markers=0 if selected else None,
        **options,
    )


def cause(row):
    failures = [i for i in issued(findings([row])) if i.key != "corpus/cuda"]
    (issue,) = failures
    return issue


def closed(issue, *rows):
    return issue.key in changes(findings(list(rows)), [issue], "close")


@pytest.mark.parametrize(
    "outcome",
    [
        "invalid",
        "degraded",
        "validator-timeout",
        "translator-error",
        "refused",
        "timeout",
    ],
)
def test_failed_or_successful_samples_never_resolve_a_whole_file(outcome):
    original = cause(cell("a.cu", "hlsl", outcome, "prior error"))
    for current in (
        "sampled",
        "invalid",
        "degraded",
        "validator-timeout",
        "unvalidated",
        "translator-error",
        "refused",
        "timeout",
    ):
        assert not closed(original, record(current, "another error"))
    assert closed(original, cell("a.cu", "hlsl", "usable"))


@pytest.mark.parametrize(
    "outcome",
    [
        "invalid",
        "degraded",
        "validator-timeout",
        "unvalidated",
        "translator-error",
        "refused",
    ],
)
def test_only_the_same_selection_or_a_whole_pass_can_restore_a_sample(outcome):
    issue = cause(record(outcome, "bad unit"))
    assert not closed(issue)
    assert not closed(issue, record("sampled", entries=("k0", "k8")))
    assert not closed(issue, record("sampled", source="b"))
    assert not closed(issue, record("invalid", "different cause"))
    assert not closed(issue, record("timeout"))
    assert not closed(issue, cell("a.cu", "hlsl", "sampled", kernels=9))
    assert closed(issue, record("sampled"))
    assert closed(issue, cell("a.cu", "hlsl", "usable"))


def test_native_sample_check_needs_the_same_entries_and_total_even_at_the_same_count():
    issue = cause(record("invalid", "failure"))
    assert not closed(issue, record("sampled", entries=("k0", "k3", "k8")))
    assert not closed(issue, record("sampled", total=10))
    assert not closed(issue, record("sampled", entries=("k0", "k4", "k4")))
    assert closed(issue, record("sampled", entries=("k8", "k0", "k4")))


@pytest.mark.parametrize(
    "change",
    [
        {"commands": []},
        {"commands": ["check k0", "check k4"]},
        {"commands": ["check k0", "", "check k8"]},
        {"markers": 1},
        {"errors": ["error: bad entry"]},
        {"message": "compiler error: bad entry"},
        {"exception": "WorkerError"},
        {"diagnosticCode": "unsupported"},
        {"sample": {"count": 3, "entries": ["k0", "k4", "k8"]}},
        {"outcome": "usable"},
    ],
)
def test_inconsistent_sample_success_cannot_resolve_an_issue(change):
    issue = cause(record("invalid", "failure"))
    assert not closed(issue, record("sampled") | change)


def test_old_worker_result_is_ambiguous_only_for_a_configured_sample():
    manifest = deepcopy(MANIFEST)
    manifest["slices"]["ours"]["units"][0]["kernelSamples"] = {"hlsl": 3}
    old = cause(cell("a.cu", "hlsl", "translator-error", "old failure"))
    another_error = cell("a.cu", "hlsl", "refused", "different failure")
    assert old.key not in changes(findings([another_error], manifest), [old], "close")
    assert closed(old, another_error)
    rerun = dict(another_error, sample=None)
    assert old.key in changes(findings([rerun], manifest), [old], "close")


def test_reporting_the_same_cause_keeps_the_whole_item_until_a_full_rerun():
    whole = cell("a.cu", "hlsl", "invalid", "lost member")
    failed = record("invalid", "lost member")
    original = cause(whole)
    assert cause(failed).key == original.key
    plans, _ = engine.plan(findings([failed]), [original])
    (update,) = (a for a in plans if a.key == original.key and a.kind == "edit")
    assert items_of(original.body) < items_of(update.body)
    patched = engine.applied([original], [(update, original.number, original.id)])
    assert not closed(patched[0], record("sampled"))
    assert closed(patched[0], cell("a.cu", "hlsl", "usable"))


def test_grouped_cross_backend_failure_waits_for_both_whole_and_exact_sample():
    left = record("invalid", "missing field")
    right = cell("a.cu", "glsl", "invalid", "missing field")
    (ticket,) = (i for i in issued(findings([left, right])) if i.key != "corpus/cuda")
    assert len(items_of(ticket.body)) == 2
    good = record("sampled")
    full = cell("a.cu", "glsl", "usable")
    assert not closed(ticket, good)
    assert not closed(ticket, full)
    assert closed(ticket, good, full)


def test_partial_artifact_conflicts_cannot_decide_an_earlier_sample(tmp_path):
    issue = cause(record("invalid", "bad unit"))
    passed = tmp_path / "pass.jsonl"
    conflict = tmp_path / "other.jsonl"
    passed.write_text(json.dumps(record("sampled")))
    conflict.write_text(json.dumps(cell("a.cu", "hlsl", "usable")))
    for paths in ([passed, conflict], [conflict, passed], [tmp_path / "missing.jsonl"]):
        assert not closed(issue, *cli._corpus_records(paths, True))
    assert closed(issue, *cli._corpus_records([passed, passed], True))
