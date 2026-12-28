"""A newer daily checkout must never undo a previously measured coverage decision."""

import json
from dataclasses import replace

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tools.coverage import execution
from tools.coverage.github import GitHubError
from tools.tracker import __main__ as cli
from tools.tracker import engine
from tools.tracker.client import GitHub
from tools.tracker.model import items_of, key_of
from tools.tracker.sources import coverage

HEAD = "f" * 40
ROWS = "a" * 40
MATRIX = "b" * 40


class History(GitHub):
    def __init__(self, comparisons):
        super().__init__("o/r")
        self.comparisons = comparisons
        self.calls = []

    def _api(self, method, path, payload=None):
        assert method == "GET" and payload is None
        self.calls.append(path)
        for commit, answer in self.comparisons.items():
            if path == f"compare/{commit}...{HEAD}?per_page=1":
                if isinstance(answer, Exception):
                    raise answer
                return answer
        pytest.fail(f"Unexpected request for {path}")


def changed(commit, *paths):
    return {
        "status": "ahead",
        "merge_base_commit": {"sha": commit},
        "files": [{"filename": path, "status": "modified"} for path in paths],
    }


def report(rows=ROWS, matrix=MATRIX, outcome="refused"):
    backend = backend_row("rust", "output", [feature_entry("test_name", outcome)])
    cell = backend_row("cuda", "output", [feature_entry("operation", outcome)])
    return coverage_report(backend) | {
        "commit": rows,
        "matrix": {"commit": matrix},
        "pairs": [cell | {"source": "cuda", "target": "metal"}],
    }


@pytest.fixture
def daily(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", HEAD)
    monkeypatch.setattr(coverage.pairs, "keys", lambda rows: {})
    path = tmp_path / "coverage.json"

    def read(data, github):
        path.write_text(json.dumps(data))
        parsed = []
        monkeypatch.setattr(cli, "_file", parsed.append)
        cli.main(
            ["--repository", "o/r", "file", "--coverage", str(path), "--allow-partial"]
        )
        return cli._scans(parsed[0], github)

    return read


def applied(actions):
    return engine.applied([], [(action, n, n) for n, action in enumerate(actions, 1)])


def test_daily_tracker_reconciles_rows_and_matrix_independently(daily):
    github = History({MATRIX: changed(MATRIX, "crosstl/translator/parser.py")})
    scans = daily(report(HEAD), github)
    actions, waiting = engine.plan(scans, [])
    assert waiting == 0 and len(actions) == 3
    assert len(github.calls) == 1
    for action in actions:
        assert key_of(action.body) == action.key
        if action.key.startswith("matrix/"):
            assert f"https://github.com/o/r/commit/{MATRIX}" in action.body
        else:
            assert "Later changes" not in action.body
    existing = applied(actions)
    assert engine.plan(scans, existing) == ([], 0)
    fixed = daily(report(HEAD, MATRIX, "supported"), github)
    changes, _ = engine.plan(fixed, existing)
    assert [(a.kind, a.key.split("/")[0]) for a in changes] == [("close", "refusal")]
    confirmed = daily(report(HEAD, HEAD, "supported"), github)
    assert [a.kind for a in engine.plan(confirmed, existing)[0]] == ["close"] * 3


def test_an_active_branch_can_report_new_findings_without_regressing_existing_issues(
    daily,
):
    github = History({ROWS: changed(ROWS, "tools/coverage/runner.py")})
    scans = daily(report(ROWS, ROWS), github)
    assert len(github.calls) == 1 and all(s.create_only for s in scans)
    actions, waiting = engine.plan(scans, [], new=1)
    assert (
        waiting == 1 and len(actions) == 2
    )  # One tracking issue plus one new finding.
    new, waiting = engine.plan(scans, applied(actions), new=1)
    assert waiting == 0 and len(new) == 1 and new[0].kind == "create"
    assert items_of(new[0].body)
    existing = applied(actions + new)
    newer = [replace(i, body=i.body + "\nNewer evidence") for i in existing]
    assert engine.plan(scans, newer) == ([], 0)
    closed = [replace(i, state="closed", reason="completed") for i in newer]
    assert engine.plan(scans, closed) == ([], 0)
    duplicates = [replace(i, number=i.number + 10, id=i.id + 10) for i in newer]
    assert engine.plan(scans, newer + duplicates) == ([], 0)
    assert engine.plan(daily(report(ROWS, ROWS, "supported"), github), newer) == ([], 0)


def test_verified_documentation_changes_can_clear_issues_and_renames_cannot(daily):
    data = report(ROWS, ROWS, "supported")
    existing = applied(engine.plan(daily(report(HEAD, HEAD), History({})), [])[0])
    docs = changed(ROWS, "docs/README.md", "tools/tracker/text.py", "tests/test_cli.py")
    scans = daily(data, History({ROWS: docs}))
    assert [a.kind for a in engine.plan(scans, existing)[0]] == ["close"] * 3
    docs["files"][0].update(
        status="renamed", previous_filename="tools/coverage/runner.py"
    )
    assert engine.plan(daily(data, History({ROWS: docs})), existing) == ([], 0)


def test_truncated_comparison_cannot_establish_recovery(daily):
    history = History({ROWS: changed(ROWS, *[f"docs/{n}.md" for n in range(300)])})
    assert all(s.create_only for s in daily(report(ROWS, ROWS), history))


@pytest.mark.parametrize(
    "paths, expected",
    [
        (["tools/coverage/opencl.py"], False),
        (["tools/coverage/probes.py"], False),
        ([f"docs/{i}.md" for i in range(300)], False),
        (["crosstl/translator/parser.py"], True),
        (["docs/README.md"], True),
    ],
)
def test_probe_builder_changes_require_an_updated_measurement(daily, paths, expected):
    missing = feature_entry(
        "async_work_group_copy",
        "untested",
        detail="no probe for parameters of type event_t",
    )
    row = backend_row("opencl", "output", [missing])
    data = report(ROWS, ROWS)
    data["backends"].append(row)
    history = History({ROWS: changed(ROWS, *paths)})
    scans = daily(data, history)
    actions, _ = engine.plan(scans, [])
    key = "probe/opencl/validator"
    assert len(history.calls) == 1
    assert any(a.key.startswith("refusal/") for a in actions)
    assert any(a.key == key for a in actions) is expected
    current = daily(data | {"commit": HEAD, "matrix": {"commit": HEAD}}, History({}))
    [created] = [a for a in engine.plan(current, [])[0] if a.key == key]
    assert not any(a.key == key for a in engine.plan(scans, applied([created]))[0])


def test_stale_groups_keep_independent_probe_and_translation_failures(daily):
    data = report(ROWS, ROWS, "supported")
    data["backends"] = [
        backend_row(
            "opencl",
            "output",
            [
                feature_entry(
                    "copy", "untested", detail="no probe for parameters of type event_t"
                ),
                feature_entry(
                    "cos",
                    "untested",
                    detail="the probe itself is rejected: invalid identifier",
                ),
            ],
        )
    ]
    device = "vulkan-lavapipe"

    def missing(source, target, name, role):
        reason = (
            f"on {device}, {role} did not run (invalid)\nerror: line 36: invalid layout"
        )
        feature = feature_entry(name, "supported", "compute") | {"unrun": [reason]}
        return backend_row(source, "input", [feature]) | {
            "source": source,
            "target": target,
            "executes": True,
            "executed": 0,
            "executions": {},
        }

    data["pairs"] = [
        missing("wgsl", "glsl", "shared-memory", "its native probe"),
        missing("hlsl", "wgsl", "barrier-in-loop", "the translation"),
    ]
    current = daily(data | {"commit": HEAD, "matrix": {"commit": HEAD}}, History({}))
    actions, waiting = engine.plan(current, [])
    assert not waiting and len(actions) == 2
    assert all(len(items_of(a.body)) == 2 for a in actions)
    for paths in (["tools/coverage/execution.py"], [f"docs/{n}" for n in range(300)]):
        older = daily(data, History({ROWS: changed(ROWS, *paths)}))
        kept, waiting = engine.plan(older, [])
        assert not waiting
        assert {a.key: items_of(a.body) for a in kept} == {
            "probe/opencl/validator": {"opencl/output/function/cos"},
            f"pair-check/wgsl/runtime/{device}": {
                f"runtime/{device}/hlsl/wgsl/compute/barrier-in-loop"
            },
        }
        assert all(
            "event_t" not in a.body and "shared-memory" not in a.body for a in kept
        )
        assert all(f"/commit/{ROWS}" in a.body for a in kept)
        assert engine.plan(older, applied(actions)) == ([], 0)


@pytest.mark.parametrize(
    "answer",
    [
        GitHubError("unavailable"),
        {"status": "diverged"},
        {"status": "behind"},
        {"status": "ahead"},
        changed(MATRIX, "docs/README.md"),
        changed(ROWS) | {"files": None},
        changed(ROWS) | {"files": [{"status": "renamed", "filename": "docs/file"}]},
    ],
)
def test_an_unknown_revision_cannot_change_issues_or_block_a_current_section(
    daily, answer, capsys
):
    scans = daily(report(ROWS, HEAD), History({ROWS: answer}))
    assert [s.name for s in scans] == ["translation matrix", "matrix probe checks"]
    assert "::warning::" in capsys.readouterr().out


@pytest.mark.parametrize(
    "stamp", [None, {}, "bad", {"commit": 42}, {"commit": "bad/argument"}]
)
def test_missing_matrix_commit_never_inherits_the_row_revision(daily, stamp):
    data = report(HEAD)
    data["matrix"] = stamp
    assert [s.name for s in daily(data, History({}))] == [
        "coverage rows",
        "native probe checks",
    ]
    del data["matrix"]
    assert [s.name for s in daily(data, History({}))] == [
        "coverage rows",
        "native probe checks",
    ]


def test_local_explicit_replay_does_not_require_github(daily, monkeypatch):
    monkeypatch.delenv("GITHUB_SHA")
    assert len(daily(report(), History({}))) == 4


def test_current_rows_and_pairs_need_positive_results_for_previously_reported_features(
    daily,
):
    initial = daily(report(HEAD, HEAD), History({}))
    issues = [
        issue for issue in applied(engine.plan(initial, [])[0]) if items_of(issue.body)
    ]
    assert len(issues) == 3
    reduced = report(HEAD, HEAD, "supported")
    reduced["backends"][0]["features"][0]["name"] = "different"
    reduced["pairs"][0]["features"][0]["name"] = "other"
    assert engine.plan(daily(reduced, History({})), issues) == ([], 0)
    complete = daily(report(HEAD, HEAD, "supported"), History({}))
    assert [a.kind for a in engine.plan(complete, issues)[0]] == ["close"] * 3


def test_daily_probes_and_execution_failures_use_one_verified_ancestor(daily):
    data = report(ROWS, ROWS, "supported")
    data["backends"][0] = backend_row(
        "rust",
        "output",
        [
            feature_entry(
                "sqrt",
                "untested",
                detail="the probe itself is rejected: unsupported intrinsic",
            )
        ],
    )
    device = "vulkan-lavapipe"
    data["pairs"][0] = backend_row(
        "glsl",
        "input",
        [
            feature_entry("abs", "untested", detail="spirv-val is not installed"),
            feature_entry("sin", "supported") | {
                "runtime_failures": {device: "timeout"},
                "unrun": [f"on {device}, the translation did not run (timeout)"],
            },
        ],
    ) | {
        "source": "glsl",
        "target": "spirv",
        "executes": True,
        "executed": 0,
        "executions": {},
    }
    github = History({ROWS: changed(ROWS, "tools/coverage/runner.py")})
    scans = daily(data, github)
    assert len(github.calls) == 1
    actions, waiting = engine.plan(scans, [])
    assert not waiting
    assert {a.key for a in actions} == {
        "probe/rust/validator",
        "pair-check/spirv-val",
        f"runtime/pair/glsl/spirv/{device}",
    }
    assert all(a.kind == "create" and f"/commit/{ROWS}" in a.body for a in actions)
    newer = [
        replace(i, body=i.body + "\nMore recent failures") for i in applied(actions)
    ]
    assert engine.plan(scans, newer) == ([], 0)
    del data["matrix"]
    assert {a.key for a in engine.plan(daily(data, github), [])[0]} == {
        "probe/rust/validator"
    }


def test_large_matrix_trackers_wait_for_the_same_complete_inventory(daily):

    def measured(count, outcome):
        data = report(HEAD, HEAD, "supported")
        data["pairs"] = [
            backend_row(
                "cuda",
                "output",
                [
                    feature_entry(
                        f"large_operation_{n}",
                        outcome,
                        detail="shared unsupported operation",
                    )
                    for n in range(count)
                ],
            )
            | {"source": "cuda", "target": "metal"}
        ]
        return daily(data, History({}))

    actions, _ = engine.plan(measured(5000, "refused"), [])
    assert len(actions) == 2 and actions[0].key == "matrix/metal"
    assert all(items_of(a.body) and len(a.body) < 60000 for a in actions)
    issues = applied(actions)
    assert engine.plan(measured(4999, "supported"), issues) == ([], 0)
    closed, _ = engine.plan(measured(5000, "supported"), issues)
    assert [a.kind for a in closed] == ["close", "close"]


def test_a_changed_stand_in_does_not_file_a_stale_mismatch_or_clear_an_open_one(daily):
    device = "vulkan-lavapipe"
    detail = f"on {device}, the translation {execution.DIVERGED}"

    def cell(source, name, diagnostic):
        feature = feature_entry(name, "wrong", "compute", diagnostic) | {
            "runtime": device
        }
        return backend_row(source, "output", [feature]) | {
            "source": source,
            "target": "glsl",
            "executes": True,
            "executed": 1,
            "executions": {device: 1},
        }

    data = report(HEAD, MATRIX, "supported")
    data["pairs"] = [cell("cuda", "subgroup-size", detail + "\n" + execution.STAND_IN)]
    current = daily(data | {"matrix": {"commit": HEAD}}, History({}))
    filed, _ = engine.plan(current, [])
    key = "construct/cuda/subgroup-size"
    assert {a.key for a in filed} == {key, "matrix/glsl"}
    unchanged = daily(
        data, History({MATRIX: changed(MATRIX, "crosstl/translator/parser.py")})
    )
    assert {a.key for a in engine.plan(unchanged, [])[0]} == {key, "matrix/glsl"}

    for paths in (["tools/coverage/pairs.py"], [f"docs/{n}" for n in range(300)]):
        history = History({MATRIX: changed(MATRIX, *paths)})
        historical = daily(data, history)
        assert engine.plan(historical, []) == ([], 0)
        assert engine.plan(historical, applied(filed)) == ([], 0)
        # A direct source comparison in the same target still has independent evidence.
        mixed = data | {"pairs": [*data["pairs"], cell("hlsl", "sin", detail)]}
        actions, _ = engine.plan(daily(mixed, history), [])
        assert [a.kind for a in actions] == ["create", "create"]
        assert actions[0].key == "matrix/glsl"
        assert actions[1].key.startswith("matrix/glsl/")
        assert all(f"/commit/{MATRIX}" in action.body for action in actions)
