"""A WGSL shader validated with Naga alone cannot confirm a missing Tint check."""

from dataclasses import replace

import pytest

from tests.coverage.issue_cases import backend_row, feature_entry
from tests.tracker.test_published_checker_fixes import published
from tests.tracker.test_published_fixes import COMMIT, PUBLICATION, Repo, ticket
from tools.coverage import report
from tools.tracker import coverage_revisions, engine
from tools.tracker.model import items_marker, items_of
from tools.tracker.sources import probes


def _scan(route, *features):
    row = backend_row("wgsl", route, list(features)) | {"validator": "naga"}
    if route == "pair":
        row.update(source="glsl", target="wgsl")
        del row["language"], row["direction"]
        data = published(pairs=[row])
    else:
        data = published(row)
    stored = report.dumps(data)
    data = report.loads(stored)
    scan = (probes.matrix if route == "pair" else probes.rows)(data, "o/r")
    confirmed = coverage_revisions.verified_checks(data, COMMIT)
    assert report.dumps(data) == stored
    return scan, confirmed


def _published(scan, confirmed, old):
    repo = Repo(ticket(1, old.key, title=old.title, body=old.body))
    return coverage_revisions.close_fixed(
        [scan],
        repo,
        COMMIT,
        PUBLICATION,
        passed=frozenset(),
        checks=confirmed,
        apply=True,
    )


@pytest.mark.parametrize("route", ["input", "output", "pair"])
def test_tint_only_recovers_after_confirmed_dual_validation(route):
    missing = feature_entry("cos", "untested", detail="tint is not installed")
    outage, _ = _scan(route, missing)
    (action,), _ = engine.plan([outage], [])
    assert action.key == (
        "pair-check/tint" if route == "pair" else "probe/wgsl/validator"
    )
    prefix = "glsl/wgsl" if route == "pair" else f"wgsl/{route}"
    program = f"{prefix}/function/cos"
    marker = "validator/tint/" + program
    assert items_of(action.body) == {marker}
    (issue,) = engine.applied([], [(action, 1, 1)])
    assert engine.plan([outage], [issue]) == ([], 0)
    # Earlier reports identified the missing tool only in Affected checks.
    legacy = replace(
        issue,
        body=issue.body.replace(
            items_marker([marker]), items_marker([program])
        ).replace("\n", "\r\n"),
    )
    generic = feature_entry("cos", "supported")
    passed = dict(generic, validation_target="tint")
    for cases in (
        (generic,),
        (dict(passed, validation_target="unknown"),),
        (dict(passed, validator="other"),),
        (dict(passed, outcome="refused"),),
        (dict(passed, outcome="wrong"),),
        (dict(passed, category="type"),),
        (passed, generic),
        (generic, passed),
        (passed, missing),
        (missing, passed),
        (passed, passed),
        (passed,),
    ):
        scan, confirmed = _scan(route, *cases)
        expected = cases == (passed,)
        assert (marker in scan.observed) == expected
        assert (marker in confirmed.get(scan.owned[0], ())) == expected
        for old in (issue, legacy):
            actions, _ = engine.plan([scan], [old])
            assert any(a.kind == "close" for a in actions) == expected
            assert _published(scan, confirmed, old) == int(expected)


def test_a_confirmation_for_naga_does_not_resolve_the_second_compiler():
    a, b = (
        feature_entry(name, "untested", detail=f"{tool} is not installed")
        for tool, name in (("naga", "abs"), ("tint", "cos"))
    )
    both, _ = _scan("input", a, b)
    (finding,) = both.findings
    (issue,) = engine.applied([], [(finding, 1, 1)])
    before, after = "wgsl/input/function/abs", "wgsl/input/function/cos"
    naga, tint = "validator/naga/" + before, "validator/tint/" + after
    assert items_of(issue.body) == {naga, tint}
    old = replace(
        issue,
        body=issue.body.replace(
            items_marker([naga, tint]), items_marker([naga, after])
        ),
    )
    first = feature_entry("abs", "supported")
    second = feature_entry("cos", "supported")
    partial, confirmed = _scan("input", first, second)
    assert engine.plan([partial], [old]) == ([], 0)
    assert not _published(partial, confirmed, old)
    update, _ = _scan("input", first, b)
    (edit,), _ = engine.plan([update], [old])
    assert edit.kind == "edit" and items_of(edit.body) == {tint}
    complete, confirmed = _scan("input", first, dict(second, validation_target="tint"))
    assert _published(complete, confirmed, old) == 1


@pytest.mark.parametrize("route", ["input", "output", "pair"])
def test_compiler_outages_are_independent_and_retain_their_original_scores(route):
    def interrupted(name, tool):
        return dict(
            feature_entry(
                name,
                "wrong",
                detail="could not verify the translation: worker timed out",
            ),
            validation_timeout=tool,
        )

    first, second = interrupted("cos", "naga"), interrupted("sin", "tint")
    scan, _ = _scan(route, first, second)
    opened, waiting = engine.plan([scan], [])
    assert not waiting
    if route == "pair":
        assert {a.key for a in opened} == {"pair-check/tint", "pair-check/naga"}
    else:
        assert [a.key for a in opened] == ["probe/wgsl/validator"]
    prefix = "glsl/wgsl" if route == "pair" else f"wgsl/{route}"
    tint = f"validator/tint/{prefix}/function/sin"
    naga = f"validator/naga/{prefix}/function/cos"
    assert set().union(*(items_of(a.body) for a in opened)) == {naga, tint}
    assert sum("Tint check timed out." in a.body for a in opened) == 1
    original = engine.applied([], [(a, n, n) for n, a in enumerate(opened, 1)])
    assert engine.plan([scan], original) == ([], 0)
    a, b = feature_entry("cos", "supported"), feature_entry("sin", "supported")
    partial, checks = _scan(route, a, b)
    protected = next(i for i in original if tint in items_of(i.body))
    assert not _published(partial, checks, protected)
    assert all(
        action.number != protected.number
        for action in engine.plan([partial], original)[0]
    )
    done, checks = _scan(route, a, dict(b, validation_target="tint"))
    assert _published(done, checks, protected) == 1
    assert {
        action.number
        for action in engine.plan([done], original)[0]
        if action.kind == "close"
    } == {i.number for i in original}


def test_interrupted_sample_draw_cannot_resolve_a_previous_translation_timeout():
    name = "textureSample"
    first = dict(
        feature_entry(name, "wrong", detail="texture sampling draw: worker timed out"),
        validation_timeout="tint",
    )
    scan, _ = _scan("input", first)
    (original,), _ = engine.plan([scan], [])
    (issue,) = engine.applied([], [(original, 1, 1)])
    reason = "could not verify native texture sampling draw: worker timed out"
    partial = dict(
        feature_entry(name, "supported"), validation_timeout="naga", unrun=[reason]
    )
    scan, checks = _scan("input", partial)
    assert not _published(scan, checks, issue)
    (edit,), _ = engine.plan([scan], [issue])
    assert edit.kind == "edit" and reason in edit.body
    assert items_of(edit.body) == {
        f"validator/{tool}/wgsl/input/function/{name}" for tool in ("naga", "tint")
    }
    (updated,) = engine.applied([issue], [(edit, 1, 1)])
    assert engine.plan([scan], [updated]) == ([], 0)
    done, confirmed = _scan(
        "input", dict(feature_entry(name, "supported"), validation_target="tint")
    )
    assert _published(done, confirmed, updated) == 1
    (closed,), _ = engine.plan([done], [updated])
    assert closed.kind == "close"
    for bad in (
        dict(name="abs"),
        dict(category="type"),
        dict(validation_target="tint"),
        dict(unrun=[]),
        dict(unrun=[reason, reason]),
        dict(unrun=["not selected"]),
        dict(detail="unrelated failure"),
        dict(withheld=["webgpu-vulkan"]),
        dict(validation_timeout="dxc"),
        dict(runtime="webgpu-vulkan"),
        dict(validator="other"),
        dict(validation_timeout=""),
    ):
        malformed, _ = _scan("input", dict(partial, **bad))
        assert not malformed.findings
    paired, _ = _scan("pair", partial)
    assert not paired.findings
