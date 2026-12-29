"""What the tracker does with findings and the issues that already exist."""

import re
from dataclasses import replace

import pytest

from tools.tracker import engine
from tools.tracker.model import (
    LABEL,
    MARKER,
    Action,
    Finding,
    Issue,
    Scan,
    items_marker,
    items_of,
    key_of,
)


def finding(key, weight=1, **extra):
    body = f"{MARKER.format(key)}\n{items_marker([f'{key}#item'])}\nwhat fails\n"
    labels = extra.pop("labels", (LABEL, "bug", "priority:low", "good first issue"))
    return Finding(key, f"title of {key}", body, labels, weight=weight, **extra)


def scan(*findings, owned=("a/",), **extra):
    return Scan("test", list(findings), owned, **extra)


def issue_for(found, number, **extra):
    issue = Issue(
        number,
        found.key,
        "open",
        found.title,
        found.body,
        found.labels,
        id=number * 10,
        milestone=found.milestone,
    )
    return replace(issue, **extra)


def summary(actions):
    return [(action.kind, action.key) for action in actions]


class Repository:
    """An in-memory GitHub."""

    repository = "o/r"

    def __init__(self, issues=(), closers=(), history=()):
        self.issues = list(issues)
        self.closers = dict(closers)
        self.history = dict(history)
        self.linked = []

    def managed(self):
        return list(self.issues)

    def closing_commit(self, number):
        return self.closers.get(number, "")

    def contains(self, head, commit):
        return commit in self.history.get(head, ())

    def apply(self, action):
        number = action.number or max((i.number for i in self.issues), default=0) + 1
        self.issues = engine.applied(self.issues, [(action, number, number * 10)])
        return number, number * 10

    def link(self, parent, child):
        self.linked.append((parent, child))
        self.issues = [
            replace(issue, has_parent=True) if issue.id == child else issue
            for issue in self.issues
        ]


def quiet(line):
    pass


def test_a_run_files_the_weightiest_findings_up_to_its_limit_and_later_runs_the_rest():
    found = [finding(f"a/{n}", weight=n) for n in range(1, 5)]
    urgent = finding("a/urgent", labels=(LABEL, "priority:high"))
    tracking = finding("a/tracking", structural=True)
    everything = scan(*found, urgent, tracking)
    repository = Repository()
    engine.reconcile([everything], repository, new=2, apply=True, log=quiet)
    assert [i.key for i in repository.issues] == ["a/tracking", "a/urgent", "a/4"]
    _, waiting = engine.plan([everything], repository.issues, 2)
    assert waiting == 1
    engine.reconcile([everything], repository, new=9, apply=True, log=quiet)
    assert len(repository.issues) == 6
    assert engine.reconcile([everything], repository, apply=True, log=quiet) == []


def test_confirmed_failures_go_first_within_priority_and_share_the_same_limit():
    high = (LABEL, "priority:high")
    jobs = [finding(f"a/job-{n}", weight=10, labels=high) for n in range(30)]
    tracking = finding("a/summary", structural=True)
    broken = finding("a/bug", labels=high, direct_evidence=True)
    lower = finding("a/lower", weight=30, direct_evidence=True)
    stale = replace(broken, key="b/older", weight=2)
    scans = [scan(stale, create_only=True), scan(*jobs, lower, broken, tracking)]
    changes, waiting = engine.plan(scans, [], new=2)
    assert summary(changes) == [
        ("create", tracking.key),
        ("create", broken.key),
        ("create", jobs[0].key),
    ]
    assert waiting == 31
    # An existing finding cannot consume the next day's budget or displace a higher priority.
    existing = engine.applied(
        [], [(action, n, n) for n, action in enumerate(changes, 1)]
    )
    changes, waiting = engine.plan(scans, existing, new=1)
    assert summary(changes) == [("create", jobs[1].key)]
    assert waiting == 30


def test_a_dry_run_changes_nothing():
    repository = Repository()
    lines = []
    engine.reconcile([scan(finding("a/1"))], repository, log=lines.append)
    assert repository.issues == []
    assert lines == ["create    new     title of a/1"]


def test_deferred_index_reports_the_remaining_plan_without_extra_reads_or_writes():
    high = (LABEL, "bug", "priority:high")
    first = finding("conformance/x", labels=high, direct_evidence=True, weight=3)
    next_case = finding("matrix/hlsl/abc", labels=high, direct_evidence=True)
    job = finding("run/demo/abc", labels=high, weight=10)
    older = finding("matrix/glsl/def", labels=high, direct_evidence=True, weight=2)
    probe = finding("probe/rust/validator", weight=19)
    observed = finding("a/existing")
    settled = finding("a/decided")
    prior = [
        issue_for(observed, 1),
        issue_for(settled, 2, state="closed", reason="not_planned"),
    ]
    scans = [
        scan(
            probe,
            settled,
            observed,
            job,
            next_case,
            first,
            finding("a/tiny", file=False),
            finding("a/summary", structural=True),
            commit="b" * 40,
        ),
        scan(older, create_only=True, commit="c" * 40),
    ]
    expected, waiting = engine.plan(scans, prior, new=1)
    assert waiting == 4
    assert summary(expected) == [("create", "a/summary"), ("create", first.key)]

    class SingleRead(Repository):
        def managed(self):
            assert not hasattr(self, "read")
            self.read = True
            return super().managed()

    for apply in (False, True):
        repository = SingleRead(prior)
        lines = []
        assert (
            engine.reconcile(scans, repository, new=1, apply=apply, log=lines.append)
            == expected
        )
        assert len(repository.issues) == len(prior) + (2 if apply else 0)
        assert [s.split() for s in lines if s.startswith("deferred ")] == [
            ["deferred", "1", "high", "direct", "1", "b" * 12, next_case.key],
            ["deferred", "2", "high", "other", "10", "b" * 12, job.key],
            ["deferred", "3", "high", "historical", "2", "c" * 12, older.key],
            ["deferred", "4", "low", "other", "19", "b" * 12, probe.key],
        ]
        assert any("--show KEY" in s for s in lines)

    # Each run computes its own queue. A recovered finding does not carry over.
    lines = []
    actions = engine.reconcile(
        [scan(probe, observed, job, owned=())],
        Repository(repository.issues),
        new=1,
        log=lines.append,
    )
    assert summary(actions) == [("create", job.key)]
    assert [s.split()[-1] for s in lines if s.startswith("deferred ")] == [probe.key]


def test_deferred_index_bounds_untrusted_fields_and_preserves_the_total():
    unsafe = "\n```\n::warning::/private/runner\n"
    keys = [unsafe, "matrix/" + "x" * 5000, "probe/../private", "/private/log"]
    hidden = [
        replace(finding(key, weight=10**50), title=unsafe, body=unsafe) for key in keys
    ]
    many = [finding(f"matrix/rust/{n:03}") for n in range(210)]
    lines = []
    assert (
        engine.reconcile(
            [scan(*many, *hidden, commit=unsafe)], Repository(), new=0, log=lines.append
        )
        == []
    )
    index = [line.split() for line in lines if line.startswith("deferred ")]
    assert len(index) == 200
    assert all(row[-3:] == ["-", "-", "-"] for row in index[:4])
    assert index[-1][-1] == "matrix/rust/195"
    assert "214 more new issues wait for a later run" in lines
    assert "14 more deferred issues are outside this preview" in lines
    assert all(
        "\n" not in line and "private" not in line and len(line) < 180 for line in lines
    )


def test_an_issue_whose_finding_is_gone_is_closed_only_when_its_source_measured_it():
    kept, gone = finding("a/kept"), finding("a/gone")
    issues = [issue_for(kept, 1), issue_for(gone, 2)]
    other = replace(issue_for(gone, 3), key="b/other")
    actions, _ = engine.plan([scan(kept)], [*issues, other])
    assert [(a.kind, a.number, a.reason) for a in actions] == [
        ("close", 2, "completed")
    ]
    # The source did not run, or could not measure what the issue covers.
    assert engine.plan([scan(kept, owned=())], issues)[0] == []
    unsure = scan(kept, unmeasured=frozenset({"a/gone#item"}))
    assert engine.plan([unsure], issues)[0] == []


def test_an_issue_of_two_sources_is_closed_once_and_only_when_both_measured_it():
    issues = [issue_for(finding("a/gone"), 2)]
    sure, unsure = scan(), scan(unmeasured=frozenset({"a/gone#item"}))
    (action,) = engine.plan([sure, sure], issues)[0]
    assert (action.kind, action.number) == ("close", 2)
    assert engine.plan([sure, unsure], issues)[0] == []


def test_a_partial_run_keeps_previous_items_and_shows_new_failures():
    first = finding("a/one")
    earlier = "in an absent shard"
    body = first.body.replace(
        items_marker(items_of(first.body)), items_marker([earlier, "fixed"])
    )
    repository = Repository([issue_for(first, 1, body=body)])
    fresh = replace(first, body=first.body.replace("what fails", "a new failure"))
    covered = frozenset({"a/one#item", "fixed"})
    partial = scan(fresh, observed=covered)
    (edit,) = engine.reconcile([partial], repository, apply=True, log=quiet)
    assert (edit.kind, edit.number) == ("edit", 1)
    assert "a new failure" in edit.body and earlier in edit.body
    assert items_of(edit.body) == {"a/one#item", earlier}
    assert engine.plan([partial], repository.issues) == ([], 0)
    # No failure in a partial run does not clear the absent shard's failure.
    assert engine.plan([scan(observed=covered)], repository.issues) == ([], 0)
    complete = covered | {earlier}
    (update,) = engine.plan([scan(fresh, observed=complete)], repository.issues)[0]
    assert update.body == fresh.body
    (close,) = engine.plan([scan(observed=complete)], repository.issues)[0]
    assert close.kind == "close"


def test_untested_items_survive_edits_even_when_other_scans_ran_them():
    previous = "old|runtime"
    issue = issue_for(finding("a/one"), 1, body=items_marker([previous]))
    sure = scan(finding("a/one"), observed=frozenset({previous}))
    unsure = scan(unmeasured=frozenset({previous}))
    (edit,) = engine.plan([sure, unsure], [issue])[0]
    assert items_of(edit.body) == {"a/one#item", previous}
    assert engine.plan([scan(observed=frozenset())], [issue]) == ([], 0)
    assert engine.plan([scan(), unsure], [issue]) == ([], 0)


def test_ownership_is_by_whole_key_or_prefix_with_a_slash():
    owner = scan(owned=("matrix/gles", "matrix/gles/"))
    assert owner.owns("matrix/gles")
    assert owner.owns("matrix/gles/1")
    assert not owner.owns("matrix/gles3")


def test_what_a_person_changed_after_filing_is_left_alone():
    found = finding("a/1", milestone="Every feature")
    edited = issue_for(
        found,
        1,
        labels=(LABEL, "bug", "priority:high"),
        milestone="Another",
        has_parent=True,
    )
    assert engine.plan([scan(found)], [edited]) == ([], 0)
    stripped = replace(edited, labels=("priority:high",), milestone="")
    (action,) = engine.plan([scan(found)], [stripped])[0]
    assert (action.kind, action.labels, action.milestone) == (
        "edit",
        (LABEL, "bug"),
        "Every feature",
    )


@pytest.mark.parametrize(
    "closed,reopened",
    [
        ({"reason": "completed"}, True),
        ({"reason": "not_planned"}, False),
        ({"reason": "duplicate"}, False),
        ({"reason": "completed", "labels": ("limitation",)}, False),
    ],
)
def test_only_an_issue_closed_as_done_is_reopened(closed, reopened):
    found = finding("a/1")
    issue = issue_for(found, 1, state="closed", **closed)
    kinds = [action.kind for action in engine.plan([scan(found)], [issue])[0]]
    assert kinds == (["reopen"] if reopened else [])


def test_a_measurement_older_than_the_fix_does_not_reopen_the_issue():
    found = finding("a/1")
    closed = issue_for(found, 1, state="closed", reason="completed")
    before = scan(found, commit="old")
    after = scan(found, commit="new")
    repository = Repository(
        [closed], closers={1: "fix"}, history={"new": {"fix"}, "old": set()}
    )
    assert engine.reconcile([before], repository, apply=True, log=quiet) == []
    actions = engine.reconcile([after], repository, apply=True, log=quiet)
    assert summary(actions) == [("reopen", "a/1")]


def test_copies_of_an_issue_are_closed_in_favour_of_the_oldest_open_one():
    found = finding("a/1")
    closed = issue_for(found, 1, state="closed", reason="duplicate")
    keep, copy = issue_for(found, 2), issue_for(found, 3)
    # Missing measurements leave the whole source alone, including any duplicate reports.
    assert engine.plan([scan(owned=("b/",))], [copy, keep]) == ([], 0)
    (action,) = engine.plan([scan(found)], [copy, closed, keep])[0]
    assert action.duplicate_of == (keep.number, keep.id)
    assert (action.kind, action.number, action.reason, action.comment) == (
        "close",
        3,
        "duplicate",
        "Duplicate of #2.",
    )


def test_a_small_finding_keeps_an_issue_it_has_and_never_gets_a_new_one():
    small = finding("a/1", file=False)
    assert engine.plan([scan(small)], []) == ([], 0)
    assert engine.plan([scan(small)], [issue_for(small, 1)]) == ([], 0)


def test_two_findings_with_one_key_are_an_error():
    with pytest.raises(ValueError, match="share the key a/1"):
        engine.plan([scan(finding("a/1")), scan(finding("a/1"))], [])


def test_new_issues_are_linked_under_their_parent_within_the_run():
    parent = finding("a/parent", structural=True)
    child = finding("a/child", parent="a/parent")
    repository = Repository()
    engine.reconcile([scan(parent, child)], repository, apply=True, log=quiet)
    numbers = {issue.key: issue.number for issue in repository.issues}
    assert repository.linked == [(numbers["a/parent"], numbers["a/child"] * 10)]
    assert (
        engine.reconcile([scan(parent, child)], repository, apply=True, log=quiet) == []
    )


def test_historical_findings_can_link_only_children_created_in_this_run():
    parent = finding("a/parent", structural=True)
    child = finding("a/child", parent=parent.key)
    new = finding("a/new", parent=parent.key)
    repository = Repository([issue_for(parent, 1), issue_for(child, 2)])
    historical = scan(parent, child, new, create_only=True)
    assert engine.reconcile([historical], repository, new=0, log=quiet) == []
    engine.reconcile([historical], repository, apply=True, log=quiet)
    assert repository.linked == [(1, 30)]
    assert engine.reconcile([historical], repository, apply=True, log=quiet) == []


def test_a_full_parent_gives_way_to_the_next_one():
    parents = [
        Issue(1, "full", "open", "", "", children=engine.CHILDREN - 1),
        Issue(2, "epic", "open", "", ""),
    ]
    children = [Issue(n, "", "open", "", "") for n in (3, 4)]
    moved = Issue(5, "", "open", "", "", has_parent=True)
    done = Issue(6, "", "closed", "", "")
    wanted = {n: ("full", "epic") for n in range(1, 7)}
    del wanted[2]
    found = engine.links(wanted, [*parents, *children, moved, done])
    assert [(a.number, a.parent) for a in found] == [
        (1, "epic"),
        (3, "full"),
        (4, "epic"),
    ]


def test_markers_survive_any_item_name():
    names = {"a,b", "x --> y", "shaders/ü.comp|glsl", "operator<<"}
    marker = items_marker(names)
    assert items_of(f"text\n{marker}\ntext") == names
    assert re.fullmatch(r"<!-- crosstl-tracker items=[^\s<>]+ -->", marker)
    assert key_of("<!-- crosstl-coverage key=tracking/wgsl/input -->") == (
        "tracking/wgsl/input"
    )
    assert key_of(None) == ""


def test_an_action_describes_itself_on_one_line():
    assert Action("close", "k", 5, "Title", reason="completed").describe() == (
        "close     #5      Title (completed)"
    )
    assert Action("link", "k", 5, "Title", parent="epic/metal").describe() == (
        "link      #5      under epic/metal"
    )


def test_a_partial_update_caps_the_sample_text_and_keeps_every_item():
    measured = {f"current/long project/case {i:05d}" for i in range(3000)}
    missing = {f"earlier/long project/case {i:05d}" for i in range(3000)}
    found = finding("a/1")
    issue = issue_for(found, 1)
    previous = replace(issue, body=items_marker(missing))
    body = (
        f"{MARKER.format(found.key)}\n{items_marker(measured)}\n"
        + "affected input\n" * 4000
        + "\n### Reproduce\n\nrun the original target"
    )
    current = replace(found, body=body)
    (edit,) = engine.plan([scan(current, observed=frozenset(measured))], [previous])[0]
    assert len(edit.body) <= 60_000
    assert items_of(edit.body) == measured | missing
    assert key_of(edit.body) == found.key
    assert "### Reproduce" in edit.body


def test_damaged_measurements_cannot_close_or_overwrite_a_report():
    current = finding("a/1")
    issue = replace(issue_for(current, 1), body="<!-- crosstl-tracker items=z1:bad -->")
    for report in [scan(current), scan()]:
        with pytest.warns(UserWarning, match="evidence is unreadable"):
            assert engine.plan([report], [issue]) == ([], 0)


def test_large_issue_marker_round_trip_is_exact_and_bounded(monkeypatch):
    from tools.tracker import model

    programs = {f"ours:src/folder {i}/name+µ.comp|metal" for i in range(5_000)}
    marker = items_marker(programs)
    assert len(marker) < 30_000
    assert items_of(marker) == programs
    monkeypatch.setattr(model, "_MAX_UNPACKED", 128)
    with pytest.raises(ValueError, match="compressed issue items"):
        items_of(marker)
