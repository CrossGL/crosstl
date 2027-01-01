"""A profiled Rust checker must recover on the same direct or paired program."""

from dataclasses import replace

import pytest

from tests.coverage.issue_cases import backend_row, feature_entry
from tests.tracker.test_published_checker_fixes import published
from tests.tracker.test_published_fixes import COMMIT, PUBLICATION, Repo, ticket
from tools.coverage import report, rustgpu
from tools.coverage.model import Feature, Result
from tools.tracker import coverage_revisions, engine
from tools.tracker.model import items_of
from tools.tracker.sources import probes


def _check(direction, *features):
    row = backend_row("rust", direction, list(features))
    row["validator"] = "rust-gpu"
    if direction == "pair":
        row.update(source="glsl", target=row.pop("language"))
        del row["direction"]
        data = published(pairs=[row])
        scan = probes.matrix
    else:
        data = published(row)
        scan = probes.rows
    data = report.loads(report.dumps(data))
    return scan(data, "o/r"), coverage_revisions.verified_checks(data, COMMIT)


def _verdict(direction, *, missing=False):
    profile = rustgpu.FRAGMENT_CORE
    pair = direction == "pair"
    feature = Feature(
        "glsl" if pair else "rust",
        "control-flow",
        "discard",
        None,
        target="" if pair else profile,
    )
    return report._verdict(
        Result(
            feature,
            direction,
            "untested" if missing else "supported",
            detail="spirv-val is not installed" if missing else "",
            validator="" if missing else "rust-gpu",
            into="rust" if pair else "",
            partner_target=profile if pair else "",
        )
    )


@pytest.mark.parametrize("direction", ["input", "output", "pair"])
def test_rust_recovery_needs_the_matching_profile(direction):
    missing = _verdict(direction, missing=True)
    passed = _verdict(direction)
    gap, _ = _check(direction, missing)
    (create,), _ = engine.plan([gap], [])
    (issue,) = engine.applied([], [(create, 1, 1)])
    pair = direction == "pair"
    assert create.key == ("pair-check/spirv-val" if pair else "probe/rust/validator")
    route = "glsl/rust" if pair else f"rust/{direction}"
    program = f"{route}/control-flow/discard"
    marker = f"validator/spirv-val:{rustgpu.FRAGMENT_CORE}/{program}"
    assert engine.plan([gap], [issue]) == ([], 0)
    different = dict(passed, rust_profile=rustgpu.FRAGMENT_SAMPLE)
    for results in (
        (dict(passed, outcome="refused"),),
        (dict(passed, outcome="wrong", detail="translation failed"),),
        (dict(passed, validator="other"),),
        (dict(passed, rust_profile=""),),
        (dict(passed, rust_profile="unknown"),),
        (dict(passed, rust_profile=[]),),
        (dict(passed, validation_timeout="rust-gpu"),),
        (dict(passed, rejected=True),),
        (dict(passed, category="function"),),
        (different,),
        (passed, different),
        (different, passed),
        (missing, passed),
        (passed, missing),
    ):
        scan, confirmed = _check(direction, *results)
        assert marker not in scan.observed
        assert marker not in confirmed.get(scan.owned[0], ())
        actions, deferred = engine.plan([scan], [issue])
        assert not deferred and all(a.kind == "edit" for a in actions)
        assert all(items_of(a.body) == {marker} for a in actions)
    assert items_of(create.body) == {marker}
    fixed, confirmed = _check(direction, passed)
    assert marker in confirmed[fixed.owned[0]]
    (close,), _ = engine.plan([fixed], [issue])
    assert close.kind == "close"
    repo = Repo(ticket(1, issue.key, title=issue.title, body=issue.body))
    assert (
        coverage_revisions.close_fixed(
            [fixed],
            repo,
            COMMIT,
            PUBLICATION,
            passed=frozenset(),
            checks=confirmed,
            apply=True,
        )
        == 1
    )


@pytest.mark.parametrize("direction", ["input", "pair"])
def test_old_missing_rust_validator_requires_an_actual_validation(direction):
    missing = _verdict(direction, missing=True)
    gap, _ = _check(direction, missing)
    (create,), _ = engine.plan([gap], [])
    (issue,) = engine.applied([], [(create, 1, 1)])
    prior = replace(
        issue,
        body=issue.body.replace(
            f"validator/spirv-val%3A{rustgpu.FRAGMENT_CORE}/", ""
        ).replace("\n", "\r\n"),
    )
    assert len(items_of(prior.body)) == 1
    assert not next(iter(items_of(prior.body))).startswith("validator/")
    passed = _verdict(direction)
    for outcome in ("refused", "wrong", "supported"):
        scan, _ = _check(direction, dict(passed, outcome=outcome, rust_profile=""))
        assert engine.plan([scan], [prior]) == ([], 0)
    (edit,), _ = engine.plan([gap], [prior])
    assert edit.kind == "edit" and edit.body == issue.body
    fixed, _ = _check(direction, passed)
    (close,), _ = engine.plan([fixed], [prior])
    assert close.kind == "close"


def test_primary_and_secondary_rust_checks_recover_independently():
    primary = feature_entry("sin", "untested", detail="rust-gpu is not installed")
    secondary = _verdict("input", missing=True)
    gap, _ = _check("input", primary, secondary)
    (create,), _ = engine.plan([gap], [])
    (issue,) = engine.applied([], [(create, 1, 1)])
    assert len(items_of(issue.body)) == 2
    prior = replace(
        issue,
        body=issue.body.replace(f"validator/spirv-val%3A{rustgpu.FRAGMENT_CORE}/", ""),
    )
    unprofiled = dict(_verdict("input"), rust_profile="")
    partial, _ = _check("input", primary, unprofiled)
    (edit,), _ = engine.plan([partial], [prior])
    assert edit.kind == "edit"
    assert items_of(edit.body) == {
        "validator/rust-gpu/rust/input/function/sin",
        "validator/spirv-val/rust/input/control-flow/discard",
    }
    updated = engine.applied([prior], [(edit, 1, 1)])
    assert engine.plan([partial], updated) == ([], 0)
    accepted = feature_entry("sin", "supported")
    only_primary, _ = _check("input", accepted, unprofiled)
    assert engine.plan([only_primary], updated) == ([], 0)
    both, _ = _check("input", accepted, _verdict("input"))
    (close,), _ = engine.plan([both], updated)
    assert close.kind == "close"


def test_changed_rust_profile_cannot_displace_an_unchecked_one():
    original = _verdict("input", missing=True)
    changed = dict(original, rust_profile=rustgpu.FRAGMENT_SAMPLE)
    first, _ = _check("input", original)
    other, _ = _check("input", changed)
    (create,), _ = engine.plan([first], [])
    issues = engine.applied([], [(create, 1, 1)])
    (edit,), _ = engine.plan([other], issues)
    assert edit.kind == "edit"
    assert items_of(edit.body) == items_of(create.body) | items_of(
        other.findings[0].body
    )
    assert len(items_of(edit.body)) == 2
    updated = engine.applied(issues, [(edit, 1, 1)])
    assert engine.plan([other], updated) == ([], 0)


def test_rust_source_profile_is_not_evidence_of_a_target_checker():
    feature = _verdict("input")
    cell = backend_row("glsl", "output", [feature])
    cell.update(source="rust", target="glsl", validator="glslangValidator")
    data = published(pairs=[cell])
    scheduled = probes.matrix(data, "o/r").observed
    confirmed = coverage_revisions.verified_checks(data, COMMIT)["pair-check/"]
    for inventory in (scheduled, confirmed):
        assert "validator/glslangValidator/rust/glsl/control-flow/discard" in inventory
        assert not any(item.startswith("validator/spirv-val") for item in inventory)
