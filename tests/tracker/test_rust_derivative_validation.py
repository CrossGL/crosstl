"""A missing validator for the varying derivative draw leaves the ordinary probe intact."""

import pytest

from tests.coverage.issue_cases import backend_row, feature_entry
from tests.tracker.test_published_checker_fixes import published
from tests.tracker.test_published_fixes import COMMIT, PUBLICATION, Repo, ticket
from tools.coverage import report, rustgpu, validators
from tools.tracker import coverage_revisions, engine
from tools.tracker.model import items_of
from tools.tracker.sources import coverage, probes

NATIVE = "invalid native derivative draw: profiled Rust probes require spirv-val"
TRANSLATED = "derivative draw: profiled Rust probes require spirv-val"


def _row(source, target, *features):
    row = backend_row(target, source, list(features))
    row["validator"] = validators.TOOLS[target]
    if source not in ("input", "output"):
        row.update(source=source, target=row.pop("language"))
        del row["direction"]
    return row


def _missing(name, native):
    if native:
        return dict(feature_entry(name, "supported"), unrun=[NATIVE])
    return feature_entry(name, "wrong", detail=TRANSLATED)


def _passed(name, profile):
    return dict(feature_entry(name, "supported"), rust_profile=profile)


@pytest.mark.parametrize(
    "source,target,name,profile",
    [
        ("input", "rust", "Derivative::dfdx", rustgpu.FRAGMENT_CORE),
        ("output", "rust", "Derivative::dfdy_coarse", rustgpu.FRAGMENT_DERIVATIVE),
        ("rust", "gles", "Derivative::dfdx", rustgpu.FRAGMENT_CORE),
        ("rust", "hlsl", "Derivative::dfdx_coarse", rustgpu.FRAGMENT_DERIVATIVE),
        ("glsl", "rust", "dFdx", rustgpu.FRAGMENT_CORE),
        ("wgsl", "rust", "dpdxCoarse", rustgpu.FRAGMENT_DERIVATIVE),
    ],
)
def test_rust_draw_needs_the_profiled_validator(source, target, name, profile):
    pair = source not in ("input", "output")

    def check(*results):
        row = _row(source, target, *results)
        data = published(pairs=[row]) if pair else published(row)
        stored = report.dumps(data)
        data = report.loads(stored)
        scan = (probes.matrix if pair else probes.rows)(data, "o/r")
        verified = coverage_revisions.verified_checks(data, COMMIT)
        assert report.dumps(data) == stored
        return scan, verified

    missing = _missing(name, source == "rust" or not pair)
    gap, _ = check(missing)
    (create,), _ = engine.plan([gap], [])
    assert create.key == ("pair-check/spirv-val" if pair else "probe/rust/validator")
    role = "translated" if pair and target == "rust" else "native"
    assert f"{role} Rust derivative draw" in create.body
    assert (NATIVE if role == "native" else TRANSLATED) in create.body
    route = f"{source}/{target}" if pair else f"rust/{source}"
    marker = f"validator/spirv-val:{profile}/{route}/function/{name}"
    assert items_of(create.body) == {marker}
    (issue,) = engine.applied([], [(create, 1, 1)])
    assert engine.plan([gap], [issue]) == ([], 0)
    good = _passed(name, profile)
    wrong_profile = dict(good, rust_profile=rustgpu.FRAGMENT_SAMPLE)
    for results in (
        (feature_entry(name, "supported"),),
        (wrong_profile,),
        (dict(good, validator="other"),),
        (dict(good, category="type"),),
        (dict(good, rejected=True),),
        (dict(good, outcome="refused"),),
        (dict(good, outcome="wrong", detail="error: invalid shader"),),
        (missing, good),
        (good, missing),
        (wrong_profile, good),
        (good, wrong_profile),
    ):
        scan, confirmed = check(*results)
        assert marker not in scan.observed
        assert marker not in confirmed.get(scan.owned[0], ())
        assert not any(a.kind == "close" for a in engine.plan([scan], [issue])[0])

    fixed, confirmed = check(good)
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


def test_a_missing_derivative_check_neither_creates_nor_closes_a_translation_bug():
    def scans(*results):
        data = published(pairs=[_row("hlsl", "rust", *results)])
        return coverage.scan(data, "o/r", published=True)

    fault = feature_entry("ddx", "wrong", detail="error: invalid shader")
    (original,) = (
        f for scan in scans(fault) for f in scan.findings if not f.structural
    )
    (issue,) = engine.applied([], [(original, 1, 1)])
    missing = _missing("ddx", False)
    outage = scans(missing)
    assert [f.key for scan in outage for f in scan.findings if not f.structural] == [
        "pair-check/spirv-val"
    ]
    assert not any(a.key == issue.key for a in engine.plan(outage, [issue])[0])
    other = feature_entry("ddy", "wrong", detail="error: bad output")
    mixed = [
        f for scan in scans(other, missing) for f in scan.findings if not f.structural
    ]
    assert len(mixed) == 2
    (real,) = (f for f in mixed if f.key.startswith("matrix/rust/"))
    assert items_of(real.body) == {"hlsl/rust/ddy"}
    good = scans(_passed("ddx", rustgpu.FRAGMENT_CORE))
    assert any(
        a.key == issue.key and a.kind == "close" for a in engine.plan(good, [issue])[0]
    )


def test_unrelated_shader_diagnostics_remain_translation_failures():
    missing = _missing("ddx", False)
    for feature in (
        dict(missing, name="sin"),
        dict(missing, category="operator"),
        dict(missing, validator="other"),
        dict(missing, detail=TRANSLATED + "\nerror: invalid module"),
        dict(missing, runtime="vulkan-lavapipe"),
        dict(missing, rejected=True),
    ):
        data = published(pairs=[_row("hlsl", "rust", feature)])
        assert not probes.matrix(data, "o/r").findings
        assert any(not f.structural for f in coverage.matrix(data, "o/r").findings)
    for source, target, name in (
        ("rust", "webgl", "Derivative::dfdx"),
        ("hlsl", "glsl", "ddx"),
    ):
        data = published(pairs=[_row(source, target, _missing(name, True))])
        assert not probes.matrix(data, "o/r").findings


def test_rust_draws_share_one_checker_issue_with_other_profiled_pairs():
    def scan(original, translated, other):
        data = published(
            pairs=[
                _row("rust", "hlsl", original),
                _row("glsl", "rust", translated, other),
            ]
        )
        return probes.matrix(data, "o/r")

    native = _missing("Derivative::dfdx_coarse", True)
    translated = _missing("dFdx", False)
    primary = dict(
        feature_entry(
            "discard", "untested", "control-flow", "spirv-val is not installed"
        ),
        rust_profile=rustgpu.FRAGMENT_CORE,
    )
    issue_scan = scan(native, translated, primary)
    (create,), _ = engine.plan([issue_scan], [])
    assert create.key == "pair-check/spirv-val"
    assert len(items_of(create.body)) == 3
    assert (
        "native Rust derivative draw" in create.body
        and "translated Rust derivative draw" in create.body
    )
    (issue,) = engine.applied([], [(create, 1, 1)])

    ordinary = feature_entry("Derivative::dfdx_coarse", "supported")
    ok = _passed("dFdx", rustgpu.FRAGMENT_CORE)
    partial = scan(ordinary, ok, primary)
    (edit,), _ = engine.plan([partial], [issue])
    assert edit.kind == "edit" and items_of(edit.body) == {
        f"validator/spirv-val:{rustgpu.FRAGMENT_DERIVATIVE}/rust/hlsl/function/Derivative::dfdx_coarse",
        f"validator/spirv-val:{rustgpu.FRAGMENT_CORE}/glsl/rust/control-flow/discard",
    }
    updated = engine.applied([issue], [(edit, 1, 1)])
    assert engine.plan([partial], updated) == ([], 0)
    accepted = dict(_passed("discard", rustgpu.FRAGMENT_CORE), category="control-flow")
    assert engine.plan([scan(ordinary, ok, accepted)], updated) == ([], 0)
    passed = dict(ordinary, rust_profile=rustgpu.FRAGMENT_DERIVATIVE)
    (close,), _ = engine.plan([scan(passed, ok, accepted)], updated)
    assert close.kind == "close"
