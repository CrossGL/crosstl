"""Slang source targets need a verdict from their second compiler."""

from dataclasses import replace

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tests.tracker.test_published_fixes import COMMIT, PUBLICATION, Repo, ticket
from tools.coverage import report
from tools.coverage.model import Feature, Result
from tools.tracker import coverage_revisions, engine
from tools.tracker.model import items_of
from tools.tracker.sources import probes


def _report(direction, *features):
    row = backend_row("slang", direction, list(features))
    data = coverage_report(dict(row, validator="slangc"))
    data["commit"] = COMMIT
    return report.loads(report.dumps(data))


def _checked(name, direction, target, category="function"):
    feature = Feature("slang", category, name, None, target=target)
    return report._verdict(Result(feature, direction, "supported", validator="slangc"))


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize(
    "name,target,compiler,category",
    [
        ("cudaBlockIdx", "cuda", "nvcc", "function"),
        ("GetRenderTargetSampleCount", "hlsl", "dxc", "function"),
        ("geometry-streams", "hlsl", "dxc", "graphics"),
    ],
)
def test_secondary_compiler_must_check_the_same_slang_source(
    name, direction, target, compiler, category
):
    missing = feature_entry(
        name, "untested", category, detail=f"{compiler} is not installed"
    )
    outage = probes.rows(_report(direction, missing), "o/r")
    (create,), _ = engine.plan([outage], [])
    assert create.key == "probe/slang/validator"
    marker = f"validator/{compiler}/slang/{direction}/{category}/{name}"
    (issue,) = engine.applied([], [(create, 1, 1)])
    legacy = replace(
        issue,
        body=issue.body.replace(f"validator/{compiler}/", "").replace("\n", "\r\n"),
    )
    passed = _checked(name, direction, target, category)
    other = "cuda" if target == "hlsl" else "hlsl"
    for features in (
        (feature_entry(name, "refused", category),),
        (feature_entry(name, "wrong", category, detail="translation failed"),),
        (_checked(name, direction, "", category),),
        (_checked(name, direction, other, category),),
        (dict(passed, validator="other"),),
        (dict(passed, category="type"),),
        (dict(passed, validation_target=[]),),
        (dict(passed, validation_target="optix"),),
        (dict(passed, rejected=True),),
        (dict(passed, validation_timeout="slangc"),),
        (passed, missing),
        (missing, passed),
    ):
        data = _report(direction, *features)
        scan = probes.rows(data, "o/r")
        assert marker not in scan.observed
        assert marker not in coverage_revisions.verified_checks(data, COMMIT).get(
            "probe/", ()
        )
        for prior in (issue, legacy):
            actions, deferred = engine.plan([scan], [prior])
            assert not deferred
            if actions:
                (edit,) = actions
                assert edit.kind == "edit" and edit.key == create.key
                assert items_of(edit.body) == {marker}
                updated = engine.applied([prior], [(edit, 1, 1)])
                assert engine.plan([scan], updated) == ([], 0)

    assert items_of(create.body) == {marker}
    assert engine.plan([outage], [issue]) == ([], 0)
    fixed = _report(direction, passed)
    scan = probes.rows(fixed, "o/r")
    for prior in (issue, legacy):
        (close,), _ = engine.plan([scan], [prior])
        assert close.kind == "close" and close.key == create.key
        repo = Repo(ticket(1, create.key, title=create.title, body=prior.body))
        assert (
            coverage_revisions.close_fixed(
                [scan],
                repo,
                COMMIT,
                PUBLICATION,
                passed=coverage_revisions.verified_results(fixed, COMMIT),
                checks=coverage_revisions.verified_checks(fixed, COMMIT),
                apply=True,
            )
            == 1
        )


def test_a_legacy_slang_report_can_mix_primary_and_secondary_outages():
    def scan(*features):
        return probes.rows(_report("input", *features), "o/r")

    primary = feature_entry("sin", "untested", detail="slangc is not installed")
    secondary = feature_entry("debugBreak", "untested", detail="nvcc is not installed")
    first = scan(primary, secondary)
    (create,), _ = engine.plan([first], [])
    (issue,) = engine.applied([], [(create, 1, 1)])
    prior = replace(issue, body=issue.body.replace("validator/nvcc/", ""))
    refused = feature_entry("debugBreak", "refused")
    (change,), _ = engine.plan([scan(primary, refused)], [prior])
    assert change.kind == "edit"
    assert items_of(change.body) == {
        "validator/slangc/slang/input/function/sin",
        "validator/nvcc/slang/input/function/debugBreak",
    }
    updated = engine.applied([prior], [(change, 1, 1)])
    assert engine.plan([scan(primary, refused)], updated) == ([], 0)
    clean = _checked("sin", "input", "")
    assert engine.plan([scan(clean, refused)], updated) == ([], 0)
    (close,), _ = engine.plan(
        [scan(clean, _checked("debugBreak", "input", "cuda"))], updated
    )
    assert close.kind == "close"


def test_slang_profiles_do_not_apply_to_optix_queries_or_matrix_targets():
    entry = feature_entry(
        "GetTraversableChild", "untested", detail="nvcc is not installed"
    )
    (finding,) = probes.rows(_report("input", entry), "o/r").findings
    assert items_of(finding.body) == {"slang/input/function/GetTraversableChild"}
    assert "validation_target" not in _checked(entry["name"], "input", "optix")
    target = dict(entry, name="debugBreak")
    cell = dict(backend_row("slang", "output", [target]), source="hlsl", target="slang")
    (pair,) = probes.matrix({"pairs": [cell]}, "o/r").findings
    assert items_of(pair.body) == {"hlsl/slang/function/debugBreak"}


def test_shortened_legacy_checks_require_a_unique_inventory():
    # Both compilers are missing. One of eleven DXC items falls outside the displayed list.
    names = [f"call{i:02}" for i in range(11)]
    calls = [feature_entry(n, "untested", detail="dxc is not installed") for n in names]
    cuda = feature_entry("debugBreak", "untested", detail="nvcc is not installed")
    first = probes.rows(_report("input", cuda, *calls), "o/r")
    (create,), _ = engine.plan([first], [])
    (issue,) = engine.applied([], [(create, 1, 1)])
    legacy = replace(
        issue,
        body=issue.body.replace("validator/dxc/", "").replace("validator/nvcc/", ""),
    )
    assert "and 1 more" in legacy.body
    checked = [_checked(n, "input", "hlsl") for n in names]
    passed = _checked("debugBreak", "input", "cuda")
    partial = _report(
        "input", passed, *checked[:-1], feature_entry(names[-1], "refused")
    )
    assert engine.plan([probes.rows(partial, "o/r")], [legacy]) == ([], 0)
    clean = probes.rows(_report("input", passed, *checked), "o/r")
    (close,), _ = engine.plan([clean], [legacy])
    assert close.kind == "close"
    items = items_of(legacy.body)
    hidden = f"slang/input/function/{names[-1]}"
    for changed in (
        legacy.body.replace("and 1 more", "and 2 more"),
        legacy.body.replace("input `debugBreak`", "input `debugBreak` and 1 more"),
        legacy.body.replace("input `debugBreak`", "input `unrelated`"),
    ):
        assert hidden in probes.previous_validator_items(legacy.key, changed, items)
    for extra in ("slang/output/function/abs", "slang/input/type/debugBreak"):
        assert hidden in probes.previous_validator_items(
            legacy.key, legacy.body, items | {extra}
        )
