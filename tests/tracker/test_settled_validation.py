"""A settled shader limitation should not conceal an independent compiler outage."""

from dataclasses import replace

import pytest

from tests.coverage.issue_cases import backend_row, feature_entry
from tests.tracker.test_published_checker_fixes import published
from tests.tracker.test_published_fixes import COMMIT, OTHER, PUBLICATION, Repo, ticket
from tools.coverage import report, rustgpu, validators
from tools.tracker import coverage_revisions, engine
from tools.tracker.model import LIMITATION, MARKER, items_marker, items_of
from tools.tracker.sources import coverage, probes


def _scan(language, *features, direction="input"):
    row = backend_row(language, direction, list(features))
    row["validator"] = validators.TOOLS[language]
    data = report.loads(report.dumps(published(row)))
    return probes.rows(data, "o/r"), data


def _rejected(name="int64"):
    return feature_entry(
        name, "untested", detail=f"the probe itself is rejected: unsupported {name}"
    )


def _missing(name="cos", tool="glslangValidator"):
    return feature_entry(name, "untested", detail=f"{tool} is not installed")


def _settled(language, *features):
    scan, _ = _scan(language, *(features or [_rejected()]))
    (action,), _ = engine.plan([scan], [])
    (issue,) = engine.applied([], [(action, 1, 1)])
    return replace(
        issue, state="closed", reason="not_planned", labels=(*issue.labels, LIMITATION)
    )


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("timeout", [False, True])
def test_closed_language_limitation_leaves_an_independent_compiler_outage_visible(
    direction, timeout
):
    old = _settled("gles")
    outage = _missing()
    if timeout:
        result = "untested" if direction == "input" else "wrong"
        outage = dict(
            feature_entry("cos", result, detail="time limit"),
            validation_timeout="glslangValidator",
        )
    scan, data = _scan("gles", _rejected(), outage, direction=direction)
    (original,) = scan.findings
    assert original.key == old.key == "probe/gles/validator"
    # Keep the usual grouping when that issue is still active or has never been filed.
    (first,), _ = engine.plan([scan], [])
    assert first.key == old.key
    (update,), _ = engine.plan([scan], [replace(old, state="open", reason="")])
    assert update.kind == "edit" and update.number == old.number
    assert engine.plan([scan], [old], new=0) == ([], 1)
    (action,), _ = engine.plan([scan], [old])
    assert action.key == "probe/gles/toolchain" and action.kind == "create"
    assert items_of(action.body) == {
        f"validator/glslangValidator/gles/{direction}/function/cos"
    }
    assert "int64" not in action.body and "rejected: unsupported" not in action.body
    assert f"--direction {direction} --feature cos" in action.body
    assert outage["detail"] in action.body
    all_scans = coverage.scan(data, "o/r", published=True)
    assert engine.plan(all_scans, [old]) == ([action], 0)
    current = engine.applied([old], [(action, 2, 2)])
    assert old in current
    assert engine.plan([scan], current) == ([], 0)

    # Historical evidence can surface a new outage but cannot change an existing decision.
    class Later:
        repository = "o/r"

        def changed_paths(self, *args):
            return ["crosstl/translator/ast.py"]

    historical = coverage_revisions.for_checkout([scan], Later(), OTHER)
    (stale,), _ = engine.plan(historical, [old])
    assert stale.key == action.key and stale.body.startswith("Measured at ")
    assert stale.body.endswith(action.body)
    assert engine.plan(historical, current) == ([], 0)


def test_profiled_tool_recovers_only_when_the_exact_program_and_profile_pass():
    # Seven rejection reasons exercise the capped list used by large language reports.
    rejected = [_rejected(f"f{i}") for i in range(7)]
    old = _settled("rust", *rejected)
    assert "- and 1 more" in old.body
    old = replace(old, body=old.body.replace("\n", "\r\n"))
    name = "Derivative::dfdx"
    draw = dict(
        feature_entry(name, "supported"),
        unrun=[
            "invalid native derivative draw: profiled Rust probes require spirv-val"
        ],
    )
    missing, _ = _scan("rust", *rejected, draw)
    (created,), _ = engine.plan([missing], [old])
    assert created.key == "probe/rust/toolchain"
    assert items_of(created.body) == {
        f"validator/spirv-val:{rustgpu.FRAGMENT_CORE}/rust/input/function/{name}"
    }
    current = engine.applied([old], [(created, 2, 2)])
    good = dict(feature_entry(name, "supported"), rust_profile=rustgpu.FRAGMENT_CORE)
    for results in (
        (),
        (draw,),
        (dict(good, rust_profile=rustgpu.FRAGMENT_SAMPLE),),
        (dict(good, category="type"),),
        (dict(good, validator="other"),),
        (dict(good, outcome="refused"),),
        (good, draw),
        (draw, good),
        (good,),
    ):
        scan, doc = _scan("rust", *rejected, *results)
        expected = int(results == (good,))
        actions, _ = engine.plan([scan], current)
        assert [(a.kind, a.number) for a in actions] == [("close", 2)] * expected
        repo = Repo(ticket(2, created.key, title=created.title, body=created.body))
        assert (
            coverage_revisions.close_fixed(
                [scan],
                repo,
                COMMIT,
                PUBLICATION,
                passed=frozenset(),
                checks=coverage_revisions.verified_checks(doc, COMMIT),
                apply=True,
            )
            == expected
        )


def test_a_different_issue_owns_only_its_exact_check():
    old = _settled("gles")
    one, _ = _scan("gles", _missing())
    (first,), _ = engine.plan([one], [old])
    other = "probe/gles/unavailable"
    other_action = replace(
        first,
        key=other,
        body=first.body.replace(MARKER.format(first.key), MARKER.format(other)),
    )
    (previous,) = engine.applied([], [(other_action, 2, 2)])
    assert engine.plan([one], [previous, old]) == ([], 0)
    two, _ = _scan("gles", _missing(), _missing("sin"))
    (action,), _ = engine.plan([two], [old, previous])
    assert items_of(action.body) == {
        "validator/glslangValidator/gles/input/function/sin"
    }
    assert action.key == first.key and "--feature sin" in action.body
    both = engine.applied([old, previous], [(action, 3, 3)])
    assert engine.plan([two], both) == ([], 0)
    fixed, _ = _scan("gles", _missing(), feature_entry("sin", "supported"))
    (close,), _ = engine.plan([fixed], both)
    assert close.number == 3 and close.kind == "close"


def test_only_unambiguous_tool_failures_outside_the_settled_inventory_are_separated():
    old = _settled("gles")
    for feature in (
        _rejected("cos"),
        _missing("int64"),
        _missing(tool="unrelated"),
        dict(_missing(), validator="unrelated"),
        dict(_missing(), rejected=True),
    ):
        scan, _ = _scan("gles", feature)
        assert engine.plan([scan], [old]) == ([], 0)
    missing, _ = _scan("gles", _missing())
    marker = items_marker(items_of(old.body))
    for issue in (
        replace(old, reason="duplicate"),
        replace(old, reason="completed"),
        replace(old, labels=("automated",)),
        replace(old, title="Keep this closed"),
        replace(old, body=old.body.replace(marker, "")),
        replace(
            old, body=old.body.replace(marker, "<!-- crosstl-tracker items=z1:bad -->")
        ),
        replace(old, body=old.body.replace("### Affected checks", "### Unclear")),
        _settled("gles", _rejected(), _missing("sin")),
    ):
        assert engine.plan([missing], [issue]) == ([], 0)
    (action,), _ = engine.plan([missing], [old])
    (tool,) = engine.applied([], [(action, 2, 2)])
    suppressed = replace(
        tool, state="closed", reason="completed", labels=(*tool.labels, LIMITATION)
    )
    assert engine.plan([missing], [old, suppressed]) == ([], 0)
