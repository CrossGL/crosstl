"""The tracking issues of the translation matrix cells between CUDA, GLSL, HLSL and Metal."""

from dataclasses import replace
from itertools import product

import pytest

from tools.coverage import execution, issues, linking, pairs

from .issue_cases import (
    Repository,
    backend_row,
    coverage_report,
    feature_entry,
    hlsl_row,
    issues_after,
    kinds,
)


def _cell(source, target, **outcomes):
    row = backend_row(
        source,
        "pair",
        [
            feature_entry(name, outcome, detail=f"{name} failed")
            for name, outcome in outcomes.items()
        ],
    )
    del row["language"], row["direction"], row["offered"]
    return {"source": source, "target": target, **row}


def _report(*cells, rows=()):
    return {**coverage_report(*rows), "pairs": list(cells)}


def test_every_cell_between_two_of_the_four_languages_gets_one_tracking_issue():
    languages = (*issues.PAIR_LANGUAGES, "wgsl")
    cells = [_cell(s, t, a="refused") for s, t in product(languages, repeat=2)]
    actions = issues.plan(_report(*cells), [])
    expected = {
        f"pair/{s}/{t}" for s, t in product(issues.PAIR_LANGUAGES, repeat=2) if s != t
    }
    assert len(expected) == 12
    assert kinds(actions) == sorted(("create", key) for key in expected)


def test_a_cell_issue_lists_its_gaps_and_links_the_cell_page():
    cell = _cell("hlsl", "metal", a="supported", b="wrong", c="refused", d="untested")
    (action,) = issues.plan(_report(cell), [])
    assert action.key == "pair/hlsl/metal"
    assert action.title == "HLSL to Metal translation coverage: 33.3 % (2 gaps)"
    assert action.labels == ("coverage", "backend:hlsl", "backend:metal")
    assert issues.marker_key(action.body) == "pair/hlsl/metal"
    assert "1 supported, 1 refused, 1 wrong and 1 untested features" in action.body
    assert "the Metal compiler accepts the output" in action.body
    assert "/blob/coverage/pairs/hlsl-to-metal.md" in action.body
    assert "- [ ] `b` wrong: b failed" in action.body
    assert "- [ ] `c` refused: c failed" in action.body
    assert "`a`" not in action.body and "`d`" not in action.body


def test_a_cell_issue_closes_when_its_gaps_are_fixed_and_reopens_on_regression():
    state = issues_after(issues.plan(_report(_cell("cuda", "glsl", a="wrong")), []))
    fixed = _report(_cell("cuda", "glsl", a="supported"))
    actions = issues.plan(fixed, state)
    assert [(a.kind, a.key, a.reason) for a in actions] == [
        ("close", "pair/cuda/glsl", "completed")
    ]
    assert actions[0].title == "CUDA to GLSL translation coverage: 100.0 % (0 gaps)"
    state = issues_after(actions, state)
    assert issues.plan(fixed, state) == []
    regressed = issues.plan(_report(_cell("cuda", "glsl", a="refused")), state)
    assert [(a.kind, a.key) for a in regressed] == [("reopen", "pair/cuda/glsl")]
    assert "CUDA to GLSL has 1 gap again" in regressed[0].comment


def _image(device, outcome="supported", **other):
    cell = _cell("metal", "hlsl", image=outcome, **other)
    feature = cell["features"][0]
    feature["runtime"] = device
    if outcome == "wrong":
        feature["detail"] = f"on {device} as SPIR-V from dxc, the translation {execution.REBOUND}\nExpected one 2D r32ui image"
    return cell | dict(
        executes=True, executed=1, executions={device: 1}, runtime=device
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_pair_runtime_needs_the_same_device_and_consistent_measurements(legacy):
    device = "vulkan-lavapipe"
    (issue,) = issues_after(issues.plan(_report(_image(device, "wrong")), []))
    if legacy:
        lines = [
            s for s in issue.body.splitlines() if "crosstl-tracker items=" not in s
        ]
        issue = replace(issue, body="\r\n".join(lines))
    good = _image(device)
    for cell in (
        _cell("metal", "hlsl", image="untested", other="supported"),
        _cell("metal", "hlsl", other="supported"),
        _cell("metal", "hlsl", image="supported"),
        _image("d3d12-warp"),
        good | {"executed": 2},
        good | {"executions": {device: True}},
        good | {"runtime": ""},
        good | {
            "features": [
                good["features"][0] | {"runtime_failures": {device: "missing"}}
            ]
        },
        good | {
            "features": [good["features"][0] | {"unrun": [f"on {device}, no context"]}]
        },
    ):
        assert issues.plan(_report(cell), [issue]) == []
    assert kinds(issues.plan(_report(good), [issue])) == [("close", issue.key)]


def test_pair_retains_each_device_while_showing_new_failures_and_converges():
    first = _report(_image("vulkan-lavapipe", "wrong"))
    second = _report(_image("d3d12-warp", "wrong", other="refused"))
    state = issues_after(issues.plan(first, []))
    (edit,) = issues.plan(second, state)
    assert (edit.kind, edit.key) == ("edit", "pair/metal/hlsl")
    assert "`image` execution on `vulkan-lavapipe`" in edit.body
    assert "`image` wrong: on d3d12-warp" in edit.body
    assert "`other` refused" in edit.body
    state = issues_after([edit], state)
    assert not issues.plan(second, state)

    # The second device passes and the refusal is fixed. Neither settles the first failure.
    partial = _report(_image("d3d12-warp", other="supported"))
    (edit,) = issues.plan(partial, state)
    assert edit.kind == "edit" and "1 awaiting recheck" in edit.title
    state = issues_after([edit], state)
    assert not issues.plan(partial, state)
    fixed = _report(_image("vulkan-lavapipe"))
    (close,) = issues.plan(fixed, state)
    assert (close.kind, close.reason) == ("close", "completed")
    assert not issues.plan(fixed, issues_after([close], state))


def test_push_carrying_a_matrix_cannot_turn_an_untested_input_into_a_fix():
    previous = _report(_image("vulkan-lavapipe", "wrong", other="supported"))
    previous["commit"] = "a" * 40
    state = issues_after(issues.plan(previous, []))
    rows = coverage_report(
        backend_row(
            "metal",
            "input",
            [feature_entry("image", "untested"), feature_entry("other", "supported")],
        ),
        backend_row(
            "hlsl",
            "output",
            [feature_entry("image", "supported"), feature_entry("other", "supported")],
        ),
    )
    carried = pairs.reconcile(rows, previous)
    (cell,) = carried["pairs"]
    assert cell["score"] == 100 and cell["counts"]["untested"] == 1
    assert not issues.plan(carried, state)


def test_a_driver_link_failure_in_a_pair_is_not_fixed_by_a_compute_check():
    driver = "opengl-llvmpipe"
    failed = _cell("hlsl", "glsl", vertex="wrong")
    failed["features"][0]["detail"] = f"on {driver}, the translation {linking.UNLINKED}"
    state = issues_after(issues.plan(_report(failed), []))
    passed = _cell("hlsl", "glsl", vertex="supported")
    passed.update(executes=True, executed=1, executions={driver: 1}, runtime=driver)
    passed["features"][0]["runtime"] = driver
    assert not issues.plan(_report(passed), state)
    passed["features"][0]["linked"] = driver
    passed.update(linked=1, linker=driver)
    assert not issues.plan(_report(passed | {"linked": 0}), state)
    assert kinds(issues.plan(_report(passed), state)) == [("close", "pair/hlsl/glsl")]


def test_a_damaged_pair_inventory_cannot_close_it_or_hide_other_failures():
    failed = _report(_cell("hlsl", "metal", a="wrong"))
    (issue,) = issues_after(issues.plan(failed, []))
    broken = replace(issue, body=issue.body.replace("items=a ", "items=z1:! "))
    fresh = _report(
        _cell("hlsl", "metal", a="supported"),
        _cell("cuda", "hlsl", b="refused"),
    )
    messages = []
    actions = issues.reconcile(
        fresh, Repository([broken]), dry_run=True, log=messages.append
    )
    assert kinds(actions) == [("create", "pair/cuda/hlsl")]
    assert any(
        f"#{issue.number} has an incomplete pair checklist" in m for m in messages
    )


def test_a_reopened_zero_gap_summary_can_record_a_new_regression():
    state = issues_after(issues.plan(_report(_cell("metal", "glsl", a="refused")), []))
    fixed = _report(_cell("metal", "glsl", a="supported"))
    (closed,) = issues_after(issues.plan(fixed, state), state)
    again = _report(_cell("metal", "glsl", b="wrong"))
    (edit,) = issues.plan(again, [replace(closed, state="open")])
    assert edit.kind == "edit" and "`b` wrong" in edit.body


def test_truncated_pair_checklists_keep_each_untested_refusal(monkeypatch):
    monkeypatch.setattr(issues, "BODY_LIMIT", 2000)
    features = {f"probe_{i:03}": "refused" for i in range(60)}
    failed = _report(_cell("cuda", "glsl", **features))
    state = issues_after(issues.plan(failed, []))
    assert "more gaps" in state[0].body and "`probe_059`" not in state[0].body
    passed = dict.fromkeys(features, "supported")
    partial = _report(_cell("cuda", "glsl", **(passed | {"probe_059": "untested"})))
    (edit,) = issues.plan(partial, state)
    assert edit.kind == "edit" and "`probe_059`" in edit.body
    state = issues_after([edit], state)
    assert not issues.plan(partial, state)
    good = _report(_cell("cuda", "glsl", **passed, unrelated="untested"))
    assert kinds(issues.plan(good, state)) == [("close", "pair/cuda/glsl")]


def test_a_report_without_the_matrix_or_an_unmeasured_cell_leaves_cell_issues_alone():
    state = issues_after(issues.plan(_report(_cell("glsl", "hlsl", a="wrong")), []))
    rows_only = coverage_report(hlsl_row(b="supported", c="supported"))
    assert not [a for a in issues.plan(rows_only, state) if a.key.startswith("pair/")]
    unmeasured = _report(_cell("glsl", "hlsl", a="untested"))
    assert unmeasured["pairs"][0]["score"] is None
    assert issues.plan(unmeasured, state) == []


def test_cell_issues_do_not_disturb_the_row_issues():
    report = _report(_cell("metal", "hlsl", a="refused"), rows=(hlsl_row(),))
    created = {a.key for a in issues.plan(report, []) if a.kind == "create"}
    assert {"pair/metal/hlsl", "tracking/hlsl/output"} <= created
    state = issues_after(issues.plan(report, []))
    assert not [a for a in issues.plan(report, state) if a.key.startswith("pair/")]


def _closed(report):
    return [
        replace(i, state="closed", reason="completed")
        for i in issues_after(issues.plan(report, [], "o/r"))
    ]


@pytest.mark.parametrize("dry_run", [False, True])
def test_an_older_matrix_cannot_reopen_a_pair_when_the_rows_contain_a_fix(dry_run):
    report = _report(_cell("metal", "glsl", a="wrong"), rows=(hlsl_row(),))
    report["matrix"] = {"commit": "a" * 40}
    state = _closed(report)
    repository = Repository(
        state,
        closers={i.number: "fix" for i in state},
        history={report["commit"]: {"fix"}},
    )
    messages = []
    actions = issues.reconcile(report, repository, dry_run=dry_run, log=messages.append)
    assert {a.key for a in actions if a.kind == "reopen"} == {
        i.key for i in state if not i.key.startswith("pair/")
    }
    assert any("closed by fix" in line and "aaaaaaaaaaaa" in line for line in messages)
    assert len(repository.asked) == len(state)


def test_a_fresh_matrix_can_confirm_the_regression():
    report = _report(_cell("metal", "glsl", a="wrong"))
    report["matrix"] = {"commit": "b" * 40}
    state = _closed(report)
    repository = Repository(
        state, closers={state[0].number: "fix"}, history={"b" * 40: {"fix"}}
    )
    assert kinds(issues.reconcile(report, repository)) == [
        ("reopen", "pair/metal/glsl")
    ]
    assert issues.reconcile(report, repository) == []


def test_an_unstamped_run_checks_the_rows_commit():
    report = _report(_cell("metal", "glsl", a="wrong"))
    state = _closed(report)
    repository = Repository(state, closers={state[0].number: "fix"})
    assert issues.reconcile(report, repository) == []
    repository.history[report["commit"]] = {"fix"}
    assert kinds(issues.reconcile(report, repository)) == [
        ("reopen", "pair/metal/glsl")
    ]


@pytest.mark.parametrize(
    "stamp", [None, {}, ["bad"], {"commit": ""}, {"commit": "HEAD"}, {"commit": True}]
)
def test_an_unreadable_stamp_leaves_pair_issues_alone_without_hiding_row_findings(
    stamp,
):
    report = _report(_cell("metal", "glsl", a="wrong"), rows=(hlsl_row(),))
    opened = issues_after(issues.plan(report, []))
    report["matrix"] = stamp
    messages = []
    actions = issues.reconcile(report, Repository(), log=messages.append)
    assert actions and not any(a.key.startswith("pair/") for a in actions)
    assert any("no valid matrix revision" in m for m in messages)
    fixed = _report(_cell("metal", "glsl", a="supported")) | {"matrix": stamp}
    assert issues.plan(fixed, opened) == []


def test_a_failed_history_check_does_not_let_a_carried_matrix_reopen_an_issue():
    class Unknown(Repository):
        def contains(self, head, commit):
            raise RuntimeError("unavailable")

    report = _report(_cell("metal", "glsl", a="wrong")) | {
        "matrix": {"commit": "b" * 40}
    }
    state = _closed(report)
    repository = Unknown(state, closers={state[0].number: "fix"})
    messages = []
    assert issues.reconcile(report, repository, log=messages.append) == []
    assert any("could not verify" in line for line in messages)
