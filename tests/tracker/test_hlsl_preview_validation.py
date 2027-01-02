"""Keep a missing Shader Model 6.10 compiler distinct from an ordinary DXC pass."""

from dataclasses import replace

import pytest

from tests.coverage.issue_cases import backend_row, feature_entry
from tests.tracker.test_published_checker_fixes import published
from tests.tracker.test_published_fixes import COMMIT, PUBLICATION, Repo, ticket
from tools.coverage import report, validators
from tools.coverage.model import Feature, Result
from tools.tracker import coverage_revisions, engine
from tools.tracker.model import items_of
from tools.tracker.sources import probes


def _check(direction, *features):
    row = dict(backend_row("hlsl", direction, list(features)), validator="dxc")
    data = report.loads(report.dumps(published(row)))
    return probes.rows(data, "o/r"), coverage_revisions.verified_checks(data, COMMIT)


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize(
    "category,name",
    [
        ("function", "GetGroupWaveIndex"),
        ("method", "RayQuery.CandidateClusterID"),
    ],
)
def test_preview_recovery_needs_the_same_compiler(direction, category, name):
    feature = Feature("hlsl", category, name, None, target=validators.HLSL_PREVIEW)
    accepted = Result(feature, direction, "supported", validator="dxc")
    outage = Result(feature, direction, "untested", "dxc-preview is not installed")
    gap, _ = _check(direction, report._verdict(outage))
    (create,), _ = engine.plan([gap], [])
    assert create.key == "probe/hlsl/validator"
    (issue,) = engine.applied([], [(create, 1, 1)])
    legacy = replace(
        issue,
        body=issue.body.replace("validator/dxc-preview/", "").replace("\n", "\r\n"),
    )
    marker = f"validator/dxc-preview/hlsl/{direction}/{category}/{name}"
    assert engine.plan([gap], [issue]) == ([], 0)
    passed = report._verdict(accepted)
    ordinary = report._verdict(replace(accepted, feature=replace(feature, target="")))
    for results in (
        (ordinary,),
        (feature_entry(name, "refused", category),),
        (feature_entry(name, "wrong", category, detail="translation failed"),),
        (dict(passed, category="stage"),),
        (dict(passed, validator="other"),),
        (dict(passed, validation_target="unknown"),),
        (dict(passed, validation_target=[]),),
        (dict(passed, rejected=True),),
        (dict(passed, validation_timeout="dxc"),),
        (ordinary, passed),
        (passed, ordinary),
    ):
        scan, checks = _check(direction, *results)
        assert marker not in scan.observed
        assert marker not in checks.get("probe/", ())
        for prior in (issue, legacy):
            assert engine.plan([scan], [prior]) == ([], 0)
    assert items_of(issue.body) == {marker}
    assert passed["validation_target"] == validators.HLSL_PREVIEW
    resolved, checks = _check(direction, passed)
    assert marker in checks["probe/"]
    for prior in (issue, legacy):
        (close,), _ = engine.plan([resolved], [prior])
        assert close.kind == "close"
        repo = Repo(ticket(1, prior.key, title=prior.title, body=prior.body))
        assert (
            coverage_revisions.close_fixed(
                [resolved],
                repo,
                COMMIT,
                PUBLICATION,
                passed=frozenset(),
                checks=checks,
                apply=True,
            )
            == 1
        )


@pytest.mark.parametrize("native", [True, False])
def test_preview_timeout_keeps_the_profile_and_old_family_identity(native):
    feature = Feature(
        "hlsl", "function", "DebugBreak", None, target=validators.HLSL_PREVIEW
    )
    timeout = Result(
        feature,
        "output",
        "untested" if native else "wrong",
        detail="could not verify the shader",
        validator="" if native else "dxc",
        validation_timeout="dxc",
    )
    recorded = report._verdict(timeout)
    scan, _ = _check("output", recorded)
    (create,), _ = engine.plan([scan], [])
    (issue,) = engine.applied([], [(create, 1, 1)])
    assert "time limit" in create.body and "dxc-preview" in create.body
    assert "DXC Preview for Shader Model 6.10" in create.body
    ordinary = feature_entry("DebugBreak", "supported")
    check, _ = _check("output", ordinary)
    assert engine.plan([check], [issue]) == ([], 0)
    legacy, _ = _check(
        "output", {k: v for k, v in recorded.items() if k != "validation_target"}
    )
    (previous,), _ = engine.plan([legacy], [])
    assert items_of(previous.body) == {"validator/dxc/hlsl/output/function/DebugBreak"}
    (prior,) = engine.applied([], [(previous, 1, 1)])
    passed = report._verdict(Result(feature, "output", "supported", validator="dxc"))
    fixed, _ = _check("output", passed)
    for old in (prior, issue):
        (close,), _ = engine.plan([fixed], [old])
        assert close.kind == "close"


def test_preview_profile_cannot_be_inferred_from_the_version_or_source():
    feature = Feature(
        "hlsl", "function", "DebugBreak", None, target=validators.HLSL_PREVIEW
    )
    result = Result(feature, "input", "supported", validator="dxc")
    for other in (
        replace(result, into="wgsl"),
        replace(result, into="hlsl", feature=replace(feature, language="slang")),
        replace(result, validator="other"),
        replace(result, outcome="refused"),
        replace(result, feature=replace(feature, target=validators.HLSL_SPIRV)),
    ):
        assert "validation_target" not in report._verdict(other)
    row = backend_row("hlsl", "input", [report._verdict(result)])
    cell = dict(row, source="slang", target="hlsl", validator="dxc")
    data = published(pairs=[cell])
    for checks in (
        probes.matrix(data, "o/r").observed,
        coverage_revisions.verified_checks(data, COMMIT)["pair-check/"],
    ):
        assert "validator/dxc/slang/hlsl/function/DebugBreak" in checks
        assert not any(item.startswith("validator/dxc-preview/") for item in checks)


def test_a_primary_pass_does_not_resolve_the_preview_part_of_an_old_report():
    primary = feature_entry("abs", "untested", detail="dxc is not installed")
    missing = feature_entry(
        "DebugBreak", "untested", detail="dxc-preview is not installed"
    )
    gap, _ = _check("input", primary, missing)
    (create,), _ = engine.plan([gap], [])
    (issue,) = engine.applied([], [(create, 1, 1)])
    legacy = replace(issue, body=issue.body.replace("validator/dxc-preview/", ""))
    plain = feature_entry("DebugBreak", "supported")
    partial, _ = _check("input", primary, plain)
    (edit,), _ = engine.plan([partial], [legacy])
    assert edit.kind == "edit" and items_of(edit.body) == {
        "validator/dxc/hlsl/input/function/abs",
        "validator/dxc-preview/hlsl/input/function/DebugBreak",
    }
    updated = engine.applied([legacy], [(edit, 1, 1)])
    assert engine.plan([partial], updated) == ([], 0)
    good = feature_entry("abs", "supported")
    standard, _ = _check("input", good, plain)
    assert engine.plan([standard], updated) == ([], 0)
    fixed, _ = _check(
        "input", good, dict(plain, validation_target=validators.HLSL_PREVIEW)
    )
    (close,), _ = engine.plan([fixed], updated)
    assert close.kind == "close"
