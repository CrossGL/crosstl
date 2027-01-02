"""Differences between a translation, its duration and the checker that verifies the output."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from tools.tracker import __main__ as cli
from tools.tracker import engine, text
from tools.tracker.model import ITEMS, MARKER, items_marker, items_of, key_of
from tools.tracker.sources import corpus

from .test_sources import MANIFEST, cell


def findings(rows, manifest=MANIFEST):
    return corpus.scan(rows, manifest, "o/r", "commit")


def issued(scans):
    actions, _ = engine.plan(scans, [], new=100)
    return engine.applied([], [(a, n, n) for n, a in enumerate(actions, 1)])


def changes(scans, issues, kind):
    return {a.key for a in engine.plan(scans, issues)[0] if a.kind == kind}


def _directx_overlap():
    return cell(
        "closesthit.rchit.hlsl",
        "hlsl",
        language="hlsl",
        stages=["ray_closest_hit"],
        diagnosticCode="project.translate.directx-refused",
        message="Conflicting DirectX resource binding for 'vertices': t8 overlaps 'textures' t7-t32 "
        "(vertices: @register(t8) on resource vertices; textures: @register(t7) on resource textures)",
    )


def test_vulkan_glsl_reuses_the_same_hlsl_register_overlap_issue_as_spirv():
    fields = {
        "language": "hlsl",
        "stages": ["ray_closest_hit"],
        "diagnosticCode": "project.translate.hlsl-register-overlap",
    }
    unit = "closesthit.rchit.hlsl"
    spirv = cell(
        unit,
        "spirv",
        message="HLSL resources 'textures' and 'vertices' both claim register t8 in space0",
        **fields,
    )
    glsl = cell(
        unit,
        "glsl",
        message="Conflicting HLSL resource binding for 'vertices': register t 8 overlaps 'textures' register t 7-32",
        **fields,
    )

    def causes(*rows):
        return [f for f in findings(list(rows))[0].findings if not f.structural]

    (original,) = causes(spirv)
    for rows in ([glsl], [glsl, spirv], [spirv, glsl]):
        (issue,) = causes(*rows)
        assert issue.key == original.key
        assert items_of(issue.body) == {row["cell"] for row in rows}
        assert glsl["message"] in issue.body
    assert "--targets glsl,spirv" in issue.body
    directx = _directx_overlap()
    all_targets = [glsl, directx, spirv]
    for rows in ([directx], [directx, spirv], all_targets):
        (merged,) = causes(*rows)
        assert merged.key == original.key
        assert items_of(merged.body) == {r["cell"] for r in rows}
        assert causes(*reversed(rows)) == [merged]
    assert "--targets glsl,hlsl,spirv" in merged.body
    initial = issued(findings(all_targets))
    assert engine.plan(findings(list(reversed(all_targets))), initial) == ([], 0)
    repaired = [
        dict(r, outcome="usable", message="", diagnosticCode=None) for r in all_targets
    ]
    for i in range(len(repaired)):
        partial = repaired[:i] + repaired[i + 1 :]
        assert original.key not in changes(findings(partial), initial, "close")
    assert original.key in changes(findings(repaired), initial, "close")
    issues = issued(findings([spirv, glsl]))
    clean = [
        dict(r, outcome="usable", message="", diagnosticCode=None)
        for r in (spirv, glsl)
    ]
    for row in clean:
        assert original.key not in changes(findings([row]), issues, "close")
    assert original.key in changes(findings(clean), issues, "close")
    for other in (
        dict(spirv, message=spirv["message"].replace("space0", "space1")),
        dict(spirv, message=spirv["message"].replace("t8", "t9")),
    ):
        assert len(causes(glsl, other)) == 2
    for other in (
        dict(glsl, stages=["fragment"]),
        dict(glsl, stages=["mesh", "fragment"]),
        dict(glsl, diagnosticCode="project.translate.other"),
        dict(glsl, message=glsl["message"].replace("t 7-32", "s 7-32")),
        dict(glsl, message=glsl["message"].replace("7-32", "9-32")),
    ):
        assert len(causes(spirv, other)) == 2


def test_only_verified_directx_ranges_share_a_spirv_conflict():
    directx = _directx_overlap()
    (shared,) = (f for f in findings([directx])[0].findings if not f.structural)

    def separate(other):
        (report,) = (f for f in findings([other])[0].findings if not f.structural)
        assert report.key != shared.key and not report.previous

    for change in (
        {"language": "slang"},
        {"target": "glsl"},
        {"stages": ["fragment"]},
        {"diagnosticCode": "project.translate.hlsl-register-overlap"},
        {"message": directx["message"].split(" (")[0]},
    ):
        separate(directx | change)
    for before, after in (
        ("t7-t32", "s7-s32"),
        ("t7-t32", "t9-t32"),
        ("t7-t32", "t7-t7"),
        ("t7-t32", "t7-t32, space1"),
        ("t8 overlaps", "t8, space0 overlaps"),
        ("register(t8)", "register(t9)"),
        ("register(t7)", "register(t6)"),
        ("resource vertices", "resource normals"),
        ("textures:", "lights:"),
        ("resource textures)", "resource textures) unrelated diagnostic"),
    ):
        other = dict(directx, message=directx["message"].replace(before, after))
        separate(other)


def test_a_directx_report_moves_once_and_never_closes_on_a_repeated_failure():
    directx = _directx_overlap()
    rows = [
        directx,
        dict(
            directx,
            target="spirv",
            cell=directx["cell"].replace("|hlsl", "|spirv"),
            diagnosticCode="project.translate.hlsl-register-overlap",
            message="HLSL resources 'textures' and 'vertices' both claim register t8 in space0",
        ),
    ]
    (merged,) = (f for f in findings(rows)[0].findings if not f.structural)
    # The old DirectX-specific diagnostic may have had its own report.
    (old,) = merged.previous
    assert items_of(old.body) == {directx["cell"]}
    legacy = [
        replace(i, unclaimed=True)
        for i in issued(findings([directx | {"diagnosticCode": "legacy"}]))
    ]
    previous = next(i for i in legacy if i.key == old.key)
    actions, wait = engine.plan(findings(rows), legacy)
    changes_for_issue = [
        (a.kind, a.key) for a in actions if a.number == previous.number
    ]
    assert not wait and changes_for_issue == [("edit", merged.key)]
    assert not any(a.kind == "create" for a in actions)
    for held in (
        replace(previous, unclaimed=False),
        replace(previous, body=previous.body + " changes"),
    ):
        assert not any(
            a.number == held.number for a in engine.plan(findings(rows), [held])[0]
        )
    migrated = engine.applied(legacy, [(a, a.number, 0) for a in actions])
    assert engine.plan(findings(rows), migrated) == ([], 0)
    extra = replace(previous, number=99, id=99)
    (duplicate,), wait = engine.plan(findings(rows), migrated + [extra])
    assert not wait and (duplicate.kind, duplicate.reason, duplicate.number) == (
        "close",
        "duplicate",
        99,
    )

    # A different, healthy program with the same old diagnostic can still recover.
    other = dict(
        directx, unit="other.hlsl", cell="ours:other.hlsl|hlsl", diagnosticCode="legacy"
    )
    prior = issued(findings([other]))
    healthy = other | {"outcome": "usable", "message": "", "diagnosticCode": None}
    assert old.key in changes(findings(rows + [healthy]), prior, "close")


@pytest.mark.parametrize(
    "outcome", ["validator-timeout", "unvalidated", "harness-error"]
)
def test_checker_gaps_are_distinct_from_translator_failures(outcome):
    original = issued(findings([cell("a.cu", "hlsl", "invalid", "bad shape")]))
    unchecked = [
        cell(name, "hlsl", outcome, "tool unavailable") for name in ("a.cu", "b.cu")
    ]
    scans = findings(unchecked)
    assert changes(scans, original, "close") == set()
    (check,) = scans[0].findings
    assert check.key == f"corpus-check/hlsl/{outcome}"
    assert {"area:ci", "ci-failure", "backend:hlsl"} <= set(check.labels)
    assert "tool unavailable" in check.body
    assert "--units a.cu --targets hlsl" in check.body
    issues = issued(scans)
    assert engine.plan(findings(unchecked[::-1]), issues) == ([], 0)
    # A typed refusal does not tell us whether the checker is available again.
    again = findings([cell("a.cu", "hlsl", "usable"), cell("b.cu", "hlsl", "refused")])
    assert changes(again, issues, "close") == set()
    again = findings([cell("a.cu", "hlsl", "usable"), cell("b.cu", "hlsl", "invalid")])
    assert changes(again, issues, "close") == {check.key}
    assert any(
        f.key.startswith("corpus/") and not f.structural for f in again[0].findings
    )


def test_a_translation_timeout_measures_time_but_does_not_resolve_a_refusal():
    failed = [
        cell(name, "hlsl", message="feature missing") for name in ("a.cu", "b.cu")
    ]
    old = issued(findings(failed))
    (issue,) = (i for i in old if i.key != "corpus/cuda")
    recovered = [cell(r["unit"], "hlsl", "usable") for r in failed]
    stalled = cell("b.cu", "hlsl", "timeout", seconds=300)
    partial = findings([recovered[0], stalled])
    assert issue.key not in changes(partial, old, "close")
    assert "latency/cuda" in changes(partial, old, "create")
    repeated = findings([failed[0], stalled])
    (edit,) = (a for a in engine.plan(repeated, old)[0] if a.key == issue.key)
    assert edit.kind == "edit"
    assert items_of(edit.body) == {r["cell"] for r in failed}
    assert issue.key in changes(findings(recovered), old, "close")


@pytest.mark.parametrize("outcome", ["invalid", "degraded"])
@pytest.mark.parametrize("legacy", [False, True])
def test_output_reports_need_a_checker_verdict_for_each_program(outcome, legacy):
    failed = [cell(name, "glsl", outcome, "bad output") for name in ("a.cu", "b.cu")]
    (issue,) = (i for i in issued(findings(failed)) if i.key != "corpus/cuda")
    cells = {r["cell"] for r in failed}
    markers = {"check/" + name for name in cells}
    if legacy:
        issue = replace(
            issue, body=issue.body.replace(items_marker(markers), items_marker(cells))
        )
        assert items_of(issue.body) == cells
    good = [cell(r["unit"], "glsl", "usable") for r in failed]
    for missing in (
        "timeout",
        "worker-crash",
        "translator-error",
        "refused",
        "validator-timeout",
        "unvalidated",
        "harness-error",
    ):
        partial = findings([good[0], cell("b.cu", "glsl", missing)])
        assert issue.key not in changes(partial, [issue], "close")

    # A new failure with the same diagnosis must not replace an unchecked member.
    latest = cell("c.cu", "glsl", outcome, "bad output")
    rows = [good[0], cell("b.cu", "glsl", "timeout"), latest]
    actions, _ = engine.plan(findings(rows), [issue])
    (edit,) = (a for a in actions if a.key == issue.key)
    assert (edit.kind, edit.number) == ("edit", issue.number)
    assert items_of(edit.body) == {"check/" + r["cell"] for r in rows[1:]}
    updated = engine.applied([issue], [(edit, issue.number, issue.id)])
    assert not any(
        a.key == issue.key for a in engine.plan(findings(rows[::-1]), updated)[0]
    )
    clean = cell("c.cu", "glsl", "usable")
    assert issue.key not in changes(findings([clean]), updated, "close")
    assert issue.key in changes(findings([good[1], clean]), updated, "close")


@pytest.mark.parametrize(
    "fields",
    [
        {"commands": []},
        {"commands": None},
        {"commands": [""]},
        {"commands": [None]},
        {"commands": "dxc"},
        {"diagnosticCode": "project.translate.stage"},
        {"exception": "ValueError"},
        {"markers": 1},
        {"errors": ["validation errors"]},
        {"message": "file.hlsl:14: error: invalid conversion"},
        {"message": "unsigned DXIL"},
        {"outcome": "degraded", "commands": []},
        {"outcome": "degraded", "errors": ["bad conversion"]},
        {"outcome": "invalid", "commands": []},
        {"outcome": "invalid", "exception": "ValueError"},
    ],
)
def test_contradictory_corpus_checks_cannot_open_or_settle_reports(fields, capsys):
    first, second = (
        cell(unit, "hlsl", "invalid", "unsigned DXIL", commands=["dxc"])
        for unit in ("a.cu", "b.cu")
    )
    old = issued(findings([first, second]))
    (issue,) = (i for i in old if i.key != "corpus/cuda")
    good = dict(first, outcome="usable", message="")
    other = dict(second, outcome="usable", message="")
    broken = other | fields
    partial = findings([good, broken])
    assert not partial[0].findings
    assert not changes(partial, old, "close")
    assert "check/" + second["cell"] not in partial[0].observed
    assert "check/" + first["cell"] in partial[0].observed
    assert "::warning::Ignoring 1 contradictory corpus" in capsys.readouterr().out
    # A real failure can still be reported without dropping its unchecked sibling.
    current = findings([first, broken])
    (cause,) = (f for f in current[0].findings if not f.structural)
    assert cause.key == issue.key
    assert items_of(cause.body) == {"check/" + first["cell"]}
    (edit,) = (a for a in engine.plan(current, old)[0] if a.number == issue.number)
    assert edit.kind == "edit" and items_of(edit.body) == items_of(issue.body)
    updated = engine.applied(old, [(edit, issue.number, issue.id)])
    repeated, _ = engine.plan(findings([broken, first]), updated)
    assert not any(a.number == issue.number for a in repeated)
    assert issue.key in changes(findings([good, other]), updated, "close")


@pytest.mark.parametrize("per_entry", [False, True])
def test_webgl_preflight_rejection_and_missing_compiler_are_distinct(
    tmp_path, monkeypatch, per_entry
):
    from types import SimpleNamespace

    from tests.conformance.corpus import checks, run

    path = tmp_path / "program.glsl"
    translated = {"status": "translated"}
    if per_entry:
        translated["entryArtifacts"] = [
            {"entry": "vs_main", "stage": "vertex", "artifact": str(path)}
        ]
    monkeypatch.setattr(
        checks,
        "tool",
        lambda name: SimpleNamespace(available=False, reason="missing compiler"),
    )

    def result(version):
        path.write_text(f"#version {version}\nvoid main() {{}}\n")
        verdict = run.check_translation(translated, path, "essl", ("vertex",))
        assert verdict["commands"] == []
        outcome = run.classify(translated, verdict, path, "essl")
        return cell("a.cu", "essl", outcome, verdict["log"], commands=[])

    bad = result("450")
    assert bad["outcome"] == "invalid"
    old = issued(findings([bad]))
    (issue,) = (i for i in old if i.key != "corpus/webgl")
    assert "#version 300 es" in issue.body
    missing = result("300 es")
    assert missing["outcome"] == "unvalidated"
    current = findings([missing])
    assert {f.key for f in current[0].findings} == {"corpus-check/essl/unvalidated"}
    assert not changes(current, old, "close")
    for row in (
        dict(missing, outcome="invalid"),
        dict(bad, outcome="usable", commands=["glslangValidator"]),
        cell("a.cu", "glsl", "invalid", bad["message"], commands=[]),
    ):
        assert not findings([row])[0].findings
        assert not changes(findings([row]), old, "close")


def test_legacy_slice_marker_needs_a_full_check_even_after_a_partial_update():
    row = cell("a.cu", "glsl", "invalid", "wrong type")
    (issue,) = (i for i in issued(findings([row])) if i.key != "corpus/cuda")
    old = replace(
        issue,
        body=issue.body.replace(
            items_marker(["check/" + row["cell"]]),
            items_marker(["slice:ours|glsl"])
            + "\nThese earlier failures still need a result from another run.\n",
        ),
    )
    passed = [cell(name, "glsl", "usable") for name in ("a.cu", "b.cu", "c.cu")]
    partial = passed[1:] + [cell("a.cu", "glsl", "refused")]
    assert not changes(findings(partial), [old], "close")
    assert changes(findings(passed), [old], "close") == {old.key}


@pytest.mark.parametrize("feasibility", ["partial", "infeasible"])
def test_unsupported_stages_allow_a_refusal_but_never_a_crash_or_timeout(feasibility):
    row = cell("a.cu", "essl", "refused", feasibility=feasibility)
    assert not findings([row])[0].findings
    for outcome in ("translator-error", "worker-crash"):
        failed = findings([dict(row, outcome=outcome, diagnosticCode=None)])
        (issue,) = (f for f in failed[0].findings if not f.structural)
        assert {"bug", "priority:high", "backend:webgl"} <= set(issue.labels)
        assert changes(findings([row]), issued(failed), "close") >= {issue.key}
    for slow in (dict(row, outcome="timeout"), dict(row, seconds=21)):
        measured = findings([slow])
        (issue,) = (f for f in measured[0].findings if not f.structural)
        assert issue.key == "latency/cuda"
        assert "GLSL ES 3.00" in issue.body


def _rejected(name, feasibility="infeasible", destination="float2"):
    error = f"conversion from vector 'uint3' to '{destination}' changes size"
    return cell(
        name,
        "metal",
        "invalid",
        f"/tmp/{name}.metal:91:18: error: {error}",
        language="glsl",
        feasibility=feasibility,
        stages=["ray_callable"],
        commands=[f"xcrun -sdk macosx metal -c {name}.metal"],
        errors=[error],
    )


@pytest.mark.parametrize("feasibility", ["partial", "infeasible"])
def test_an_emitted_shader_must_compile_even_outside_the_scored_stages(feasibility):
    first = _rejected("callable1.rcall", feasibility)
    second = _rejected("callable3.rcall", feasibility)
    third = dict(
        _rejected("raygen.rgen", feasibility, "int2"), stages=["ray_generation"]
    )
    rows = [first, second, third]
    scan = findings(rows)
    (issue,) = scan[0].findings
    assert not issue.structural
    assert {"bug", "backend:metal", "priority:high"} <= set(issue.labels)
    assert items_of(issue.body) == {"check/" + row["cell"] for row in rows}
    assert "float2" in issue.body and "int2" in issue.body
    assert "--targets metal" in issue.body

    # The same failure keeps its key if the stage later joins the scored set.
    scored = findings([dict(first, feasibility="feasible"), second, third])
    (cause,) = (f for f in scored[0].findings if not f.structural)
    assert cause.key == issue.key
    assert items_of(cause.body) == items_of(issue.body)
    old = issued(scan)
    assert not engine.plan(findings(rows[::-1]), old)[0]

    other = dict(second, message="error: missing overload", errors=["missing overload"])
    assert len(findings([first, other])[0].findings) == 2
    passed = [dict(r, outcome="usable", message="", errors=[]) for r in rows]
    assert not changes(findings(passed[:2]), old, "close")
    assert changes(findings(passed), old, "close") == {issue.key}


def test_the_checker_can_supply_a_structured_error_or_a_diagnostic_line():
    row = _rejected("callable1.rcall")
    (issue,) = findings([row])[0].findings
    for variant in (dict(row, message=""), dict(row, errors=[])):
        (other,) = findings([variant])[0].findings
        assert issue.key == other.key
        assert "float2" in other.body
        assert "/tmp/" not in other.title


@pytest.mark.parametrize(
    "fields",
    [
        {"outcome": "refused", "diagnosticCode": "project.translate.stage"},
        {"outcome": "degraded"},
        {"outcome": "unvalidated"},
        {"outcome": "validator-timeout"},
        {"outcome": "harness-error"},
        {"commands": []},
        {"commands": "not a command list"},
        {"commands": [""]},
        {"commands": [None]},
        {"message": "", "errors": []},
        {"diagnosticCode": "project.translate.stage"},
        {"exception": "RuntimeError"},
        {"outcome": "usable", "commands": [], "message": "", "errors": []},
        {"outcome": "usable", "markers": 1, "message": "", "errors": []},
        {"outcome": "usable"},  # still carries compiler errors
    ],
)
def test_unverified_results_outside_the_scored_stages_do_not_open_or_close(fields):
    row = _rejected("callable1.rcall")
    old = issued(findings([row]))
    assert len(old) == 1
    missing = findings([row | fields])
    assert not missing[0].findings
    assert not changes(missing, old, "close")


def test_every_slow_target_is_listed_and_reproduced_in_the_same_bands():
    rows = [
        cell("a.cu", "hlsl", "timeout", seconds=300),
        cell("a.cu", "glsl", "usable", seconds=45),
        cell("b.cu", "metal", "usable", seconds=11),
    ]
    scans = findings(rows)
    (issue,) = (f for f in scans[0].findings if f.key == "latency/cuda")
    assert "over 30 s | timeout | —" in issue.body
    assert "over 10 s" in issue.body
    assert "--units a.cu --targets glsl,hlsl" in issue.body
    assert issue.weight == 2
    assert engine.plan(findings(rows[::-1]), issued(scans)) == ([], 0)
    # A worker can crash before recording a time. It supplies no evidence for the earlier timeout.
    incomplete = [dict(row, outcome="usable", seconds=1) for row in rows]
    incomplete[0].update(outcome="worker-crash", seconds=None)
    assert issue.key not in changes(findings(incomplete), issued(scans), "close")
    incomplete[0].update(outcome="usable", seconds=0.8)
    assert issue.key in changes(findings(incomplete), issued(scans), "close")


def test_structured_checker_errors_update_a_generic_report_in_place():
    row = cell("a.cu", "metal", "invalid", "fatal error: too many errors emitted")
    issues = issued(findings([row]))
    (old,) = (i for i in issues if i.key != "corpus/cuda")
    details = dict(row, errors=["a constant is required", "invalid threadgroup size"])
    actions, _ = engine.plan(findings([details]), issues)
    (action,) = actions
    assert (action.kind, action.key) == ("edit", old.key)
    assert "a constant is required" in action.title
    assert "invalid threadgroup size" in action.body
    assert "too many errors" not in action.body


def _limited(unit, first):
    limit = "too many errors emitted, stopping now [-ferror-limit=]"
    return cell(
        unit, "metal", "invalid", "fatal error: " + limit, errors=[first, limit]
    )


def _prior_limit_report(row):
    (issue,) = (i for i in issued(findings([row])) if i.key != "corpus/cuda")
    key = "corpus/205de796635f"  # The former shared key for the compiler's error limit.
    return replace(
        issue,
        key=key,
        body=issue.body.replace(MARKER.format(issue.key), MARKER.format(key)).replace(
            items_marker(["check/" + row["cell"]]), items_marker([row["cell"]])
        ),
    )


def test_checker_limit_does_not_combine_distinct_failures_or_change_the_budget():
    a = _limited("a.cu", "threadgroup size must be an integer constant")
    b = _limited("b.cu", "no matching function for call to 'transform'")
    scans = findings([a, b])
    failures = [f for f in scans[0].findings if not f.structural]
    assert len(failures) == len({f.key for f in failures}) == 2
    assert {next(iter(items_of(f.body))) for f in failures} == {
        "check/" + row["cell"] for row in (a, b)
    }
    assert engine.plan(findings([b, a]), issued(scans)) == ([], 0)
    limited, deferred = engine.plan(scans, [], new=1)
    assert deferred == 1 and len(limited) == 2  # One cause and the tracking issue.


@pytest.mark.parametrize(
    "state,reason", [("open", ""), ("closed", "completed"), ("closed", "not_planned")]
)
def test_unrelated_limit_failure_cannot_reopen_replace_or_inherit_an_old_decision(
    state, reason
):
    a = _limited("a.cu", "threadgroup size must be an integer constant")
    b = _limited("b.cu", "no matching function for call to 'transform'")
    old = replace(_prior_limit_report(a), state=state, reason=reason)
    for rows in ([b], [b, dict(a, outcome="usable")]):
        actions, _ = engine.plan(findings(rows), [old])
        creates = [
            ac for ac in actions if ac.kind == "create" and ac.key != "corpus/cuda"
        ]
        assert len(creates) == 1 and creates[0].key != old.key
        assert items_of(creates[0].body) == {"check/" + b["cell"]}
        expected = ["close"] if state == "open" and len(rows) == 2 else []
        assert [ac.kind for ac in actions if ac.number == old.number] == expected


def test_same_program_keeps_its_legacy_report_and_reopening_checks():
    from .test_engine import Repository, quiet

    row = _limited("a.cu", "invalid workgroup size")
    old = _prior_limit_report(dict(row, errors=[]))
    scans = findings([row])
    actions, _ = engine.plan(scans, [old])
    (edit,) = (a for a in actions if a.number == old.number)
    assert (edit.kind, edit.key, key_of(edit.body)) == ("edit", old.key, old.key)
    assert "invalid workgroup size" in edit.title
    closed = replace(old, state="closed", reason="completed")
    assert changes(scans, [closed], "reopen") == {old.key}
    assert not changes(scans, [replace(closed, reason="not_planned")], "reopen")
    repo = Repository([closed], closers={old.number: "later-fix"})
    assert not any(a.kind == "reopen" for a in engine.reconcile(scans, repo, log=quiet))


def test_repeated_limit_and_new_failure_have_separate_recovery():
    a = _limited("a.cu", "bad pointer")
    b = _limited("b.cu", "bad overload")
    old = _prior_limit_report(a)
    both = findings([b, a])
    actions, _ = engine.plan(both, [old])
    (fresh,) = (a for a in actions if a.kind == "create" and a.key != "corpus/cuda")
    assert items_of(fresh.body) == {"check/" + b["cell"]}
    (migration,) = (a for a in actions if a.number == old.number)
    assert (migration.kind, migration.key) == ("edit", old.key)
    assert items_of(migration.body) == {"check/" + a["cell"]}
    active = engine.applied(
        [old], [(a, a.number or i, a.number or i) for i, a in enumerate(actions, 10)]
    )
    assert engine.plan(findings([a, b]), active) == ([], 0)
    assert not changes(findings([b]), active, "close")
    passed = dict(a, outcome="usable", message="", errors=[])
    assert changes(findings([passed, b]), active, "close") == {old.key}

    corrupt = old.body.replace(items_marker([a["cell"]]), ITEMS.format("z1:bad"))
    with pytest.warns(UserWarning, match="evidence is unreadable"):
        changeset, _ = engine.plan(findings([b]), [replace(old, body=corrupt)])
    assert all(change.number != old.number for change in changeset)
    assert fresh.key in {change.key for change in changeset}


def test_the_programs_list_shows_the_specific_targets_of_each_failure():
    rows = [
        cell("a.cu", "hlsl", "invalid", "some error"),
        cell("b.cu", "metal", "invalid", "some error"),
    ]
    (issue,) = (f for f in findings(rows)[0].findings if not f.structural)
    assert "(ours) to HLSL" in issue.body and "(ours) to Metal" in issue.body
    assert "--units a.cu --targets hlsl --output" in issue.body


def test_a_partial_rerun_cannot_clear_a_whole_slice_or_a_missing_target():
    issue_list = issued(findings([cell("a.cu", "hlsl", "invalid", "bad type")]))
    unrelated = [cell(name, "glsl", "usable") for name in ("a.cu", "b.cu", "c.cu")]
    assert not changes(findings(unrelated), issue_list, "close")
    partial = [cell("a.cu", "hlsl", "usable")]
    assert "corpus/cuda" not in changes(findings(partial), issue_list, "close")
    full = partial + [cell(name, "hlsl", "usable") for name in ("b.cu", "c.cu")]
    assert changes(findings(full), issue_list, "close") == {i.key for i in issue_list}


@pytest.mark.parametrize(
    "field", ["cell", "language", "target", "outcome", "feasibility"]
)
def test_an_invalid_record_cannot_become_evidence_for_a_missing_program(
    tmp_path, field
):
    path = tmp_path / "results.jsonl"
    record = cell("a.cu", "glsl", "usable")
    record[field] = "unknown"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid corpus measurement"):
        corpus.read([path])


def test_large_outages_fit_and_require_evidence_from_the_omitted_programs():
    manifest = copy.deepcopy(MANIFEST)
    names = [f"some-long-project/src/real/program_{n}.cu" for n in range(1700)]
    manifest["slices"]["ours"]["units"] = [{"path": name} for name in names]
    rows = [cell(name, "metal", "unvalidated", seconds=15) for name in names]
    scans = findings(rows, manifest)
    issues = issued(scans)
    assert {i.key for i in issues} == {"corpus-check/metal/unvalidated", "latency/cuda"}
    for issue in issues:
        assert items_of(issue.body)
        assert len(issue.body) < text.BODY_LIMIT
        assert "### Reproduce" in issue.body and "### Done when" in issue.body
    resolved = [cell(name, "metal", "usable") for name in names]
    assert not changes(findings(resolved[:-1], manifest), issues, "close")
    assert changes(findings(resolved, manifest), issues, "close") == {
        i.key for i in issues
    }


def test_large_checker_reports_keep_each_cell_through_an_incomplete_update():
    manifest = copy.deepcopy(MANIFEST)
    names = [f"real-project/directory/program_{n:05d}.cu" for n in range(10_000)]
    manifest["slices"]["ours"]["units"] = [{"path": name} for name in names]
    rows = [cell(name, "metal", "unvalidated") for name in names]
    first = issued(findings(rows[:5000], manifest))
    (issue,) = first
    assert "### Reproduce" in issue.body
    assert items_of(issue.body) == {"check/" + r["cell"] for r in rows[:5000]}
    pending, _ = engine.plan(findings(rows[5000:], manifest), first)
    (update,) = pending
    assert (update.kind, update.number) == ("edit", issue.number)
    assert len(update.body) <= text.BODY_LIMIT
    assert "### Reproduce" in update.body
    assert items_of(update.body) == {"check/" + r["cell"] for r in rows}
    updated = engine.applied(first, [(update, issue.number, issue.id)])
    measured = [dict(row, outcome="usable") for row in rows]
    assert not changes(findings(measured[1:], manifest), updated, "close")
    assert changes(findings(measured, manifest), updated, "close") == {issue.key}


@pytest.mark.parametrize("seconds", [None, True, "1", -1, float("nan"), float("inf")])
def test_a_legacy_latency_issue_needs_a_measured_time(seconds):
    from dataclasses import replace

    from tools.tracker.model import items_marker

    row = cell("a.cu", "hlsl", "usable", seconds=12)
    (issue,) = issued(findings([row]))
    old = replace(issue, body=items_marker([row["cell"]]))
    assert not changes(findings([dict(row, seconds=seconds)]), [old], "close")
    assert changes(findings([dict(row, seconds=1)]), [old], "close") == {issue.key}


@pytest.mark.parametrize(
    "bad",
    ["truncated", "empty", "duplicate", "errors", "unit", "message", "diagnosticCode"],
)
def test_ci_keeps_complete_corpus_profiles_when_another_profile_is_damaged(
    tmp_path, capsys, bad
):
    linux = tmp_path / "corpus-ci-linux-x86_64/corpus/results.jsonl"
    mac = tmp_path / "corpus-ci-darwin-arm64/corpus/results.jsonl"
    linux.parent.mkdir(parents=True)
    mac.parent.mkdir(parents=True)
    good = cell("a.cu", "hlsl", "invalid", "bad type")
    linux.write_text(json.dumps(good))
    old = issued(findings([cell("a.cu", "metal", "invalid", "broken declaration")]))
    prefix = json.dumps(cell("a.cu", "metal", "usable")) + "\n"
    if bad == "empty":
        mac.write_text("")
    elif bad == "duplicate":
        mac.write_text(prefix + prefix)
    elif bad == "truncated":
        mac.write_text(prefix + "{")
    else:
        broken = cell("b.cu", "metal", "invalid", "bad compiler input")
        broken[bad] = {"invalid": True}
        mac.write_text(prefix + json.dumps(broken))
    if bad != "empty":
        with pytest.raises(ValueError):
            cli._corpus_records([linux, mac], False)
    records = cli._corpus_records([linux, mac], True)
    assert records == [good]
    assert (
        "::warning::Skipped corpus profile corpus-ci-darwin-arm64"
        in capsys.readouterr().out
    )
    assert not changes(findings(records), old, "close")
    assert any("bad type" in issue.title for issue in findings(records)[0].findings)
    assert (
        cli.main(
            [
                "file",
                "--corpus",
                str(mac),
                str(linux),
                "--allow-partial",
                "--show",
                "corpus/",
            ]
        )
        == 0
    )
    assert "bad type" in capsys.readouterr().out


def test_an_ambiguous_corpus_result_neither_closes_nor_opens_an_issue(tmp_path, capsys):
    first = tmp_path / "first"
    second = tmp_path / "second"
    passed = cell("a.cu", "hlsl", "usable")
    failed = cell("a.cu", "hlsl", "invalid", "bad type")
    other = cell("b.cu", "metal", "usable")
    first.write_text(json.dumps(passed))
    second.write_text(json.dumps(failed) + "\n" + json.dumps(other))
    original = issued(findings([failed]))
    for paths in ([first, second], [second, first]):
        records = cli._corpus_records(paths, True)
        assert records == [other]
        assert "conflicting corpus measurements" in capsys.readouterr().out
        assert engine.plan(findings(records), original) == ([], 0)
