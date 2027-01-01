"""Live conformance measurements supplement the committed regression gate."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conformance import scoreboard
from tools.tracker import __main__ as cli
from tools.tracker import check_reports, engine, text
from tools.tracker.model import items_of
from tools.tracker.sources import conformance


def result(outcome, **fields):
    return (
        dict(
            case="x_portable_pi",
            language="cgl",
            target="metal",
            config="strict",
            route="translated",
            environment="vulkan1.1",
            runtime="metal-apple",
            outcome=outcome,
            sourceSHA256="a" * 64,
            inputSHA256="b" * 64,
        )
        | fields
    )


def baseline(*records):
    return scoreboard.snapshot(records)["cells"]


def scan(*records, board=None, commit=""):
    (measured,) = conformance.scan(
        board or {},
        "o/r",
        records={scoreboard.key(r): r for r in records},
        commit=commit,
    )
    return measured


def created(measured):
    actions, _ = engine.plan([measured], [])
    return engine.applied([], [(a, n, n) for n, a in enumerate(actions, 1)])


def test_parent_lists_deferred_failures_without_changing_the_filing_budget():
    failed = result(
        "driver-rejected",
        case="g_wave_rotations",
        language="glsl",
        target="glsl",
        runtime="opengl-llvmpipe",
    )
    native = dict(failed, route="reference")
    relaxed = dict(failed, config="relaxed")
    second = result("diverged", comparison={"reason": "private driver log"})
    measured = scan(relaxed, failed, native, second)
    assert measured.findings == scan(second, native, failed, relaxed).findings
    (parent,), deferred = engine.plan([measured], [], new=0)
    assert deferred == 2 and parent.key == "conformance"
    assert "Each failing case is a sub-issue" not in parent.body
    assert "private driver log" not in parent.body
    assert "| `x_portable_pi` | CrossGL IR → Metal |" in parent.body
    assert "| `g_wave_rotations` | GLSL → GLSL |" in parent.body
    assert (
        "`opengl-llvmpipe` | `vulkan1.1` | strict | driver-rejected | driver-rejected |"
        in parent.body
    )
    assert (
        "`opengl-llvmpipe` | `vulkan1.1` | relaxed | driver-rejected | — |"
        in parent.body
    )
    assert len(items_of(parent.body)) == 3
    assert items_of(parent.body) == set().union(
        *(items_of(f.body) for f in measured.findings if f.parent)
    )
    known = engine.applied([], [(parent, 5410, 1)])
    assert engine.plan([measured], known, new=0) == ([], 2)
    actions, deferred = engine.plan([measured], known, new=1)
    assert deferred == 1 and [a.key for a in actions] == ["conformance/x_portable_pi"]


def test_parent_requires_the_measured_inputs_and_keeps_unverified_items():
    failed = result("invalid")
    native = dict(failed, route="reference", sourceSHA256="d" * 64)
    other = result("timeout", target="hlsl", runtime="d3d12-warp")
    baseline_scan = scan(failed, native, other)
    parent = baseline_scan.findings[-1]
    assert "| strict | invalid | — |" in parent.body
    pending = created(baseline_scan)
    edits, deferred = engine.plan([scan(failed)], pending)
    assert not deferred and {e.key for e in edits} == {
        "conformance",
        "conformance/x_portable_pi",
    }
    for edit in edits:
        assert edit.kind == "edit"
        assert items_of(edit.body) == items_of(parent.body)
        assert "earlier failures still need a result" in edit.body
        assert "d3d12-warp" in edit.body
    pending = engine.applied(pending, [(e, e.number, e.number) for e in edits])
    assert engine.plan([scan(failed)], pending) == ([], 0)
    assert engine.plan([scan(dict(failed, outcome="preserved"))], pending) == ([], 0)
    closed, _ = engine.plan(
        [scan(dict(failed, outcome="preserved"), dict(other, outcome="preserved"))],
        pending,
    )
    assert len(closed) == 2 and all(a.kind == "close" for a in closed)


def test_parent_bounds_the_display_without_truncating_recovery_markers():
    rows = [result("invalid", case=f"case_{i:03d}") for i in range(text.LISTED + 2)]
    parent = scan(*rows).findings[-1]
    assert parent.body.count("| `case_") == text.LISTED
    assert "2 more" in parent.body
    assert len(items_of(parent.body)) == len(rows)
    assert len(parent.body) < text.BODY_LIMIT


def test_only_a_completed_device_comparison_or_broken_guard_gets_precedence():
    execution = {"runtime": "metal-apple", "status": "executed"}
    wrong = result("diverged", execution=execution, numericalMatch=False)
    assert scan(wrong).findings[0].direct_evidence
    assert not scan(wrong, dict(wrong, route="reference")).findings[0].direct_evidence
    (board,) = conformance.scan(baseline(wrong), "o/r")
    assert not board.findings[0].direct_evidence
    guard = result("memory-corruption", execution=execution, outputGuardIntact=False)
    assert scan(guard).findings[0].direct_evidence
    for failure in (
        result("diverged"),
        dict(wrong, numericalMatch=True),
        dict(wrong, execution=dict(execution, status="unavailable")),
        dict(wrong, execution=dict(execution, runtime="another-device")),
        dict(guard, outputGuardIntact=True),
        result("worker-error"),
        result("runtime-error"),
        result("timeout"),
    ):
        assert not scan(failure).findings[0].direct_evidence


def test_new_crossgl_case_outside_the_scoreboard_is_one_issue_with_evidence():
    comparison = dict(first_index=2, got="0.99999", want="1.0", mismatches=198, n=256)
    metal = result("diverged", comparison=comparison)
    glsl = result(
        "invalid",
        target="glsl",
        runtime="opengl-llvmpipe",
        validation=[{"status": "rejected", "log": "compiling\nerror: no such member"}],
    )
    measured = scan(metal, glsl, commit="new")
    case, parent = measured.findings
    assert (case.key, case.parent, case.weight) == (
        "conformance/x_portable_pi",
        parent.key,
        2,
    )
    assert {"priority:high", "backend:crossgl", "backend:metal", "backend:glsl"} <= set(
        case.labels
    )
    assert "Expected 1.0, got 0.99999" in case.body
    assert "error: no such member" in case.body
    assert (
        "--cases x_portable_pi --targets glsl --runtimes opengl-llvmpipe" in case.body
    )
    assert "--cases x_portable_pi --targets metal --runtimes metal-apple" in case.body
    assert measured.commit == "new"
    rerun = scan(glsl, dict(metal, execution={"seconds": 5}), commit="newer")
    assert engine.plan([rerun], created(measured)) == ([], 0)


def test_each_reproduction_targets_only_the_runtime_and_settings_that_failed():
    warp = result("diverged", case="g_precise", target="hlsl", runtime="d3d12-warp")
    compiled = dict(warp, outcome="invalid", runtime="compile-only@linux")
    case = scan(
        warp,
        dict(warp, config="relaxed"),
        dict(warp, environment="vulkan1.2"),
        compiled,
        dict(compiled, config="relaxed", outcome="compiled-only"),
    ).findings[0]
    commands = [
        line.split() for line in case.body.splitlines() if line.startswith("python -m ")
    ]
    assert len(commands) == 3
    settings = {}
    for command in commands:
        assert command[:5] == [
            "python",
            "-m",
            "tests.conformance.runner",
            "--cases",
            "g_precise",
        ]
        options = dict(zip(command[5::2], command[6::2]))
        assert options["--targets"] == "hlsl"
        key = options["--runtimes"], options["--environment"]
        settings[key] = set(options["--configs"].split(","))
    assert settings == {
        ("d3d12-warp", "vulkan1.1"): {"strict", "relaxed"},
        ("d3d12-warp", "vulkan1.2"): {"strict"},
        ("none", "vulkan1.1"): {"strict"},
    }
    assert len({cmd[cmd.index("--output") + 1] for cmd in commands}) == 3
    assert "results.jsonl" in case.body and "unavailable" in case.body


@pytest.mark.parametrize(
    "outcome",
    [
        "translator-error",
        "worker-error",
        "timeout",
        "invalid",
        "interface-changed",
        "memory-corruption",
        "runtime-error",
        "driver-rejected",
        "diverged",
    ],
)
def test_actual_failures_are_reported_even_when_the_scoreboard_is_green(outcome):
    record = result(outcome)
    issue = scan(record, board=baseline(result("preserved"))).findings[0]
    assert conformance._MEANING[outcome] in issue.body


def test_an_unstarted_runtime_batch_does_not_look_like_a_crash_per_case():
    failed = result(
        "worker-error",
        execution={
            "status": "worker-error",
            "process": {"batch": "timeout", "returncode": None},
        },
    )
    assert not scan(failed).findings
    crashed = result(
        "worker-error",
        execution={
            "status": "worker-error",
            "process": {"batch": "accepted", "returncode": 139},
        },
    )
    assert "Worker exit code 139" in scan(crashed).findings[0].body


def test_typed_refusals_are_allowed_until_a_working_translation_is_lost():
    refusal = result("refused", translation={"message": "no lowering"})
    assert not scan(refusal).findings
    assert not scan(refusal, board=baseline(refusal)).findings
    issue = scan(refusal, board=baseline(result("preserved"))).findings[0]
    assert issue.direct_evidence
    assert "previously accepted" in issue.body
    assert "no lowering" in issue.body


@pytest.mark.parametrize(
    "change",
    [
        {"sourceSHA256": "c" * 64},
        {"inputSHA256": "d" * 64},
        {"constantsSHA256": "e" * 64},
        {"inputSHA256": None},
        {"sourceSHA256": "incomplete"},
        {"constantsSHA256": []},
    ],
)
def test_refusal_and_recovery_require_the_original_input(tmp_path, change):
    passed = result("preserved", case="x_glsl_wrap_0", language="glsl")
    board = tmp_path / "ci-linux.json"
    board.write_text(json.dumps(scoreboard.snapshot([passed])))
    cells = conformance.read([board])
    refusal = dict(passed, outcome="refused")
    failure = scan(refusal, board=cells)
    assert failure.findings[0].direct_evidence
    assert not scan(dict(refusal, **change), board=cells).findings

    changed = scan(dict(passed, **change), board=cells)
    assert engine.plan([changed], created(failure)) == ([], 0)
    identity = scoreboard.key(passed)
    assert not {passed["case"], identity, f"run/1/{identity}"} & changed.observed
    recovered = scan(passed, board=cells)
    assert {passed["case"], identity, f"run/1/{identity}"} <= recovered.observed
    actions, _ = engine.plan([recovered], created(failure))
    assert [a.kind for a in actions] == ["close", "close"]


def test_new_and_previous_inputs_share_an_issue_but_recover_independently():
    original = result("preserved", constantsSHA256="c" * 64)
    updated = result("preserved")
    old_board, new_board = baseline(original), baseline(updated)
    assert not scan(result("refused"), board=old_board).findings
    prior = created(scan(dict(original, outcome="invalid"), board=old_board))
    current = scan(result("diverged"), board=old_board)
    assert "different values" in current.findings[0].body
    actions, _ = engine.plan([current], prior)
    assert [a.kind for a in actions] == ["edit", "edit"]
    assert all(len(items_of(a.body)) == 2 for a in actions)
    # A scoreboard update alone cannot allow either measurement to settle the other.
    assert engine.plan([scan(updated, board=new_board)], prior) == ([], 0)
    assert engine.plan([scan(original, board=old_board)], created(current)) == ([], 0)
    resolved, _ = engine.plan([scan(original, board=new_board)], prior)
    assert [a.kind for a in resolved] == ["close", "close"]


@pytest.mark.parametrize("prior", ["preserved", "diverged", "refused"])
@pytest.mark.parametrize("matched", [False, True])
def test_removing_a_required_comparison_cannot_resolve_a_wrong_result(prior, matched):
    failed = result("diverged", numericalMatch=False, readings={"spec": True})
    board = baseline(dict(failed, outcome=prior))
    issues = created(scan(failed, board=board))
    observation = dict(
        failed, outcome="observed", readings={"spec": False}, numericalMatch=matched
    )
    reduced = scan(observation, board=board)
    assert not reduced.findings
    assert not reduced.observed
    assert engine.plan([reduced], issues) == ([], 0)
    recovered = scan(
        dict(failed, outcome="preserved", numericalMatch=True), board=board
    )
    actions, _ = engine.plan([recovered], issues)
    assert [a.kind for a in actions] == ["close", "close"]


def test_unchecked_inputs_hold_only_their_own_recovery_open():
    good = result("preserved")
    board = baseline(good)
    rejected = dict(good, outcome="refused")
    issues = created(scan(rejected, board=board))
    assert all(
        any(item.startswith("support/") for item in items_of(issue.body))
        for issue in issues
    )
    lost = dict(good, outcome="observed", readings={"spec": False})
    unrelated = result("translator-error", case="other")
    update = scan(lost, unrelated, board=board)
    actions, _ = engine.plan([update], issues)
    assert not any(a.kind == "close" for a in actions)
    assert any(a.kind == "create" and a.key == "conformance/other" for a in actions)
    assert not update.observed.intersection(items_of(issues[0].body))
    assert update == scan(unrelated, lost, board=board)


@pytest.mark.parametrize(
    "prior", ["observed", "invalid", "timeout", "memory-corruption"]
)
def test_an_observed_negative_control_can_still_verify_a_repaired_guard(prior):
    failed = result("memory-corruption")
    observation = result("observed", readings={"spec": False}, numericalMatch=False)
    current = scan(observation, board=baseline(result(prior)))
    assert not current.findings
    actions, _ = engine.plan([current], created(scan(failed)))
    assert [a.kind for a in actions] == ["close", "close"]


def test_an_observation_for_another_input_keeps_its_own_evidence():
    board = baseline(result("preserved"))
    changed = result("memory-corruption", inputSHA256="d" * 64)
    current = scan(dict(changed, outcome="observed"), board=board)
    actions, _ = engine.plan([current], created(scan(changed, board=board)))
    assert [a.kind for a in actions] == ["close", "close"]
    assert engine.plan([current], created(scan(result("diverged"), board=board))) == (
        [],
        0,
    )


def test_updating_a_scoreboard_cannot_restore_a_refused_translation():
    accepted, refused = result("preserved"), result("refused")
    issues = created(scan(refused, board=baseline(accepted)))
    for board in (
        {},
        baseline(refused),
        baseline(dict(accepted, inputSHA256="d" * 64)),
    ):
        assert engine.plan([scan(refused, board=board)], issues) == ([], 0)
        actions, _ = engine.plan([scan(accepted, board=board)], issues)
        assert [a.kind for a in actions] == ["close", "close"]


@pytest.mark.parametrize("first", [0, 1])
def test_different_versions_of_one_cell_can_recover_in_separate_runs(first):
    original, replacement = result("preserved"), result(
        "preserved", inputSHA256="d" * 64
    )
    board = baseline(original)
    issues = created(scan(result("refused"), board=board))
    changed = scan(dict(replacement, outcome="invalid"), board=board)
    actions, _ = engine.plan([changed], issues)
    issues = engine.applied(issues, [(a, a.number, a.number) for a in actions])
    assert all(len(items_of(i.body)) == 2 for i in issues)
    unrelated = scan(result("preserved", inputSHA256="e" * 64), board=board)
    assert engine.plan([unrelated], issues) == ([], 0)

    inputs = (original, replacement)
    one = scan(inputs[first], board=board)
    actions, _ = engine.plan([one], issues)
    assert [a.kind for a in actions] == ["edit", "edit"]
    for a in actions:
        assert len(items_of(a.body)) == 1
        assert not items_of(a.body) & one.observed
    issues = engine.applied(issues, [(a, a.number, a.number) for a in actions])
    assert engine.plan([one], issues) == ([], 0)
    assert engine.plan([unrelated], issues) == ([], 0)
    second = scan(inputs[1 - first], board=board)
    actions, _ = engine.plan([second], issues)
    assert [a.kind for a in actions] == ["close", "close"]


def test_reference_results_supply_context_without_creating_or_clearing_issues():
    translated = result("diverged", case="m_fixed_width_functions", language="metal")
    native = dict(translated, route="reference")
    assert not scan(native).findings
    case = scan(translated, native).findings[0]
    assert "source also failed" in case.body
    assert "priority:medium" in case.labels
    assert (
        "source also failed"
        not in scan(translated, dict(native, sourceSHA256="c" * 64)).findings[0].body
    )
    missing = [dict(row, inputSHA256=None) for row in (translated, native)]
    assert "source also failed" not in scan(*missing).findings[0].body
    assert engine.plan([scan(native)], created(scan(translated))) == ([], 0)


def _fixed_width_results():
    # Recorded counts for m_fixed_width_functions. The reference job runs strict only.
    strict = result(
        "diverged",
        case="m_fixed_width_functions",
        language="metal",
        host="Darwin",
        rule="MSL integer arithmetic",
        readings={"spec": True},
        sourceSHA256="a" * 64,
        inputSHA256="b" * 64,
        artifactSHA256="c" * 64,
        outputSHA256="d" * 64,
        inputUnchanged=True,
        outputGuardIntact=True,
        numericalMatch=False,
        execution=dict(status="executed", runtime="metal-apple", device="Apple GPU"),
        comparison=dict(
            n=3840, mismatches=518, first_index=85, want="4294934528", got="2147483648"
        ),
    )
    reference = dict(
        strict,
        route="reference",
        artifactSHA256=strict["sourceSHA256"],
        outputSHA256="e" * 64,
        comparison=dict(
            n=3840, mismatches=60, first_index=385, want="1", got="4294934529"
        ),
    )
    return strict, dict(strict, config="relaxed"), reference


def test_repeated_additional_mismatches_get_precedence_even_when_the_source_failed():
    strict, relaxed, native = _fixed_width_results()
    case, parent = scan(strict, relaxed, native).findings
    assert case.direct_evidence
    assert not parent.direct_evidence
    assert "at least 458 additional" in case.body
    assert "518 of 3840" in case.body and "60 of 3840" in case.body
    assert "source also failed" in case.body
    assert (
        "--configs relaxed,strict --output conformance-out/metal-metal-apple-vulkan1.1"
        in case.body
    )
    assert (
        "--configs strict --reference --output conformance-out/metal-metal-apple-vulkan1.1-source"
        in case.body
    )
    assert items_of(case.body) == items_of(scan(strict, relaxed).findings[0].body)
    assert len(items_of(case.body)) == 2
    # The order of the two first differences establishes neither extra failures nor recovery.
    native["comparison"]["first_index"] = 0
    assert scan(strict, relaxed, native).findings[0].direct_evidence
    native["comparison"]["first_index"] = 385
    for count in (518, 519):
        native["comparison"]["mismatches"] = count
        assert not scan(strict, relaxed, native).findings[0].direct_evidence


def test_unconfirmed_output_differences_keep_the_existing_shared_failure():
    strict, relaxed, native = _fixed_width_results()
    assert not scan(strict, native).findings[0].direct_evidence
    for change in (
        dict(artifactSHA256="f" * 64),
        dict(outputSHA256=None),
        dict(outputSHA256="f" * 64),
        dict(inputSHA256="f" * 64),
        dict(sourceSHA256="f" * 64),
        dict(constantsSHA256="f" * 64),
        dict(inputUnchanged=False),
        dict(outputGuardIntact=None),
        dict(numericalMatch=True),
        dict(execution=dict(strict["execution"], device="another GPU")),
        dict(execution=dict(strict["execution"], status="unavailable")),
        dict(readings={"spec": False}),
        dict(rule="different arithmetic"),
        dict(comparison=dict(strict["comparison"], first_index=86)),
    ):
        case = scan(strict, relaxed | change, native).findings[0]
        assert not case.direct_evidence
        assert "additional" not in case.body
        assert "--reference" not in case.body
    for change in (
        dict(outputSHA256=strict["outputSHA256"]),
        dict(artifactSHA256="f" * 64),
        dict(comparison=dict(native["comparison"], n=1)),
        dict(comparison=dict(native["comparison"], mismatches=False)),
        dict(comparison=dict(native["comparison"], mismatches=0)),
        dict(comparison=dict(native["comparison"], first_index=-1)),
    ):
        assert not scan(strict, relaxed, native | change).findings[0].direct_evidence

    # Ambiguous rule interpretations cannot prove a regression, even on matching hardware.
    readings = {"A": True, "B": False}
    ambiguous = scan(*(dict(r, readings=readings) for r in (strict, relaxed, native)))
    assert not ambiguous.findings[0].direct_evidence


def test_an_absent_or_unavailable_runtime_cannot_clear_a_regression():
    metal = result("diverged")
    warp = result("worker-error", target="hlsl", runtime="d3d12-warp")
    board = baseline(dict(metal, outcome="preserved"), dict(warp, outcome="preserved"))
    issues = created(scan(metal, warp, board=board))
    assert len(issues) == 2  # Case and parent.
    for missing in ("unavailable", "harness-error", "compiled-only"):
        partial = scan(
            dict(warp, outcome="preserved"), dict(metal, outcome=missing), board=board
        )
        assert engine.plan([partial], issues) == ([], 0)
    assert engine.plan([scan(board=board)], issues) == ([], 0)
    edits, _ = engine.plan([scan(warp, board=board)], issues)
    assert all(a.kind == "edit" for a in edits)
    assert {items_of(a.body) for a in edits} == {items_of(issues[0].body)}
    current = scan(
        dict(metal, outcome="preserved"), dict(warp, outcome="preserved"), board=board
    )
    closed, _ = engine.plan([current], issues)
    assert [a.kind for a in closed] == ["close", "close"]


def test_live_profiles_do_not_reopen_or_close_an_absent_platform():
    metal = result("invalid")
    warp = result("preserved", target="hlsl", runtime="d3d12-warp")
    board = baseline(metal, warp)
    (prior,) = conformance.scan(board, "o/r")
    issues = created(prior)
    assert len(issues) == 2
    for partial in (scan(board=board), scan(warp, board=board)):
        assert not partial.findings
        assert metal["case"] not in partial.observed
        assert engine.plan([partial], issues) == ([], 0)
    current = scan(dict(warp, outcome="diverged"), board=board)
    assert current.findings[0].weight == 1
    assert "d3d12-warp" in current.findings[0].body
    assert "metal-apple" not in current.findings[0].body
    full = scan(dict(metal, outcome="preserved"), warp, board=board)
    assert metal["case"] in full.observed
    closed, _ = engine.plan([full], issues)
    assert [a.kind for a in closed] == ["close", "close"]


def test_live_improvement_suppresses_a_stale_board_failure():
    passed = result("preserved")
    assert not scan(passed, board=baseline(result("invalid"))).findings


def test_generated_case_reproduces_the_live_family_size_and_requires_matching_evidence():
    record = result("invalid", case="x_glsl_wrap_0", language="glsl")
    one = scan(record)
    assert "--heldout-per-family 1" in one.findings[0].body
    assert "--targets metal --runtimes metal-apple" in one.findings[0].body
    assert "--cases x_glsl_wrap_0" not in one.findings[0].body
    other = scan(
        dict(record, outcome="preserved"),
        dict(record, case="x_glsl_wrap_1", outcome="preserved"),
    )
    assert engine.plan([other], created(one)) == ([], 0)


def write_profile(folder: Path, profile: str, record: dict):
    path = folder / profile / record["route"] / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record) + "\n")
    return path


def test_a_broken_profile_keeps_the_others_and_the_measured_commit(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(conformance, "SCOREBOARDS", tmp_path / "boards")
    (tmp_path / "commit.txt").write_text("a1b2c3\n")
    write_profile(tmp_path, "linux", result("invalid")).write_text("{")
    write_profile(tmp_path, "mac", result("diverged"))
    write_profile(tmp_path, "windows", result("memory-corruption", route="reference"))
    seen = []
    monkeypatch.setattr(
        engine, "reconcile", lambda scans, *a, **kw: seen.extend(scans) or []
    )
    assert cli.main(["file", "--conformance", str(tmp_path), "--allow-partial"]) == 0
    assert "::warning::Skipped linux" in capsys.readouterr().out
    (measured,) = seen
    assert measured.commit == "a1b2c3"
    assert measured.findings[0].weight == 1
    assert "computes different values" in measured.findings[0].body


@pytest.mark.parametrize(
    "bad",
    [
        {"case": "x; false"},
        {"target": "bad-label"},
        {"outcome": []},
        {"runtime": "vulkan-lavapipe; false"},
        {"environment": "vulkan1.1\nfalse"},
        {"config": "strict$(false)"},
    ],
)
def test_malformed_run_fields_never_enter_issue_commands_or_labels(tmp_path, bad):
    path = write_profile(tmp_path, "linux", result("translator-error") | bad)
    with pytest.raises(ValueError):
        conformance.results(path)


@pytest.mark.parametrize(
    "outcome, damage",
    [
        ("driver-rejected", {"validation": None}),
        ("invalid", {"validation": [None]}),
        ("invalid", {"validation": [{"status": "rejected", "log": ["broken"]}]}),
        ("diverged", {"comparison": ["broken"]}),
        ("translator-error", {"translation": ["broken"]}),
        ("timeout", {"message": {"detail": "broken"}}),
        ("runtime-error", {"execution": "broken"}),
        ("worker-error", {"execution": {"status": "worker-error", "process": 1}}),
        ("memory-corruption", {"execution": {"message": ["broken"]}}),
        ("refused", {"translation": {"status": "refused", "message": ["broken"]}}),
    ],
)
def test_partial_run_isolates_malformed_failure_details(
    tmp_path, monkeypatch, capsys, outcome, damage
):
    monkeypatch.setattr(conformance, "SCOREBOARDS", tmp_path / "boards")
    args = SimpleNamespace(conformance=tmp_path, repository="o/r", allow_partial=True)
    original = result("invalid")
    damaged = result(outcome, **damage)
    path = write_profile(tmp_path, "mac", damaged)
    neighbor = result(
        "invalid",
        case="bad_shader",
        validation=[{"status": "rejected", "log": "error: incorrect type"}],
    )
    with path.open("a") as report:
        report.write(json.dumps(neighbor) + "\n")
    write_profile(
        tmp_path,
        "windows",
        result(
            "translator-error", case="missing_type", target="hlsl", runtime="d3d12-warp"
        ),
    )
    with pytest.raises(ValueError, match="x_portable_pi"):
        conformance.results(path)
    with pytest.raises(ValueError, match="x_portable_pi"):
        check_reports.conformance(tmp_path / "mac", {"metal"}, [])
    (measured,) = cli._conformance(args)
    assert scoreboard.key(original) in capsys.readouterr().out
    assert original["case"] not in measured.observed
    assert scoreboard.key(original) not in measured.observed
    found = {f.key: f for f in measured.findings}
    assert set(found) == {
        "conformance",
        "conformance/bad_shader",
        "conformance/missing_type",
    }
    assert "incorrect type" in found["conformance/bad_shader"].body
    pending = created(scan(original))
    actions, deferred = engine.plan([measured], pending)
    assert not deferred and all(a.kind != "close" for a in actions)
    assert {a.key for a in actions if a.kind == "create"} == {
        "conformance/bad_shader",
        "conformance/missing_type",
    }

    updated = engine.applied(
        pending, [(a, a.number or i, a.number or i) for i, a in enumerate(actions, 100)]
    )
    assert engine.plan([measured], updated) == ([], 0)


def test_early_failures_keep_optional_details_and_batch_rules(tmp_path):
    early = result("translator-error")
    crash = result(
        "worker-error",
        case="crashed",
        execution={
            "status": "worker-error",
            "process": {"batch": "accepted", "returncode": 139},
        },
    )
    startup = result(
        "worker-error",
        case="unavailable",
        execution={
            "status": "worker-error",
            "process": {"batch": "timeout", "returncode": None},
        },
    )
    path = write_profile(tmp_path, "mac", early)
    with path.open("a") as report:
        for record in (crash, startup):
            report.write(json.dumps(record) + "\n")
    records = conformance.results(path)
    findings = {f.key: f for f in scan(*records.values()).findings}
    assert set(findings) == {
        "conformance",
        "conformance/x_portable_pi",
        "conformance/crashed",
    }
    assert "Worker exit code 139" in findings["conformance/crashed"].body
