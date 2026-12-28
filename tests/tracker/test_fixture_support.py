"""Acceptance is sticky across incomplete runs, diagnostics and explicit baseline refreshes."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from tools.tracker import __main__ as cli
from tools.tracker import engine, fixtures
from tools.tracker.model import items_of
from tools.tracker.sources import fixture_support

A = "examples/program.cgl"
B = "examples/another.cgl"
OK = "ok " + "e" * 64
REFUSED = f"error Refusal {'d'*64} refused project.translate.cannot-lower"
CRASH = f"error ValueError {'e'*64} crash crosstl/translator/parser.py:parse"
REJECTED = f"error ValueError {'d'*64} rejected crosstl/translator/parser.py:parse"


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    fixtures.harness.source_extensions()
    monkeypatch.setattr(fixtures.harness, "REPOSITORY", tmp_path)
    monkeypatch.setattr(fixtures.harness, "discover_inputs", lambda: [A, B])
    monkeypatch.setattr(fixtures.harness, "all_backends", lambda: ["cgl", "metal"])
    monkeypatch.setattr(fixtures, "BASELINE", tmp_path / "supported.jsonl")
    (tmp_path / "examples").mkdir()
    for name in (A, B):
        (tmp_path / name).write_text(name)
    write(tmp_path, {A: [OK, OK], B: [OK, REFUSED]})
    fixtures.update(tmp_path, fixtures.BASELINE)
    return tmp_path


def write(folder, states, seeds=fixtures.MAIN_SEEDS):
    results = {seed: {} for seed in seeds}
    programs = {}
    for path, targets in states.items():
        source = (folder / path).read_bytes()
        times = {}
        for backend, outcome in zip(("cgl", "metal"), targets):
            for seed in seeds:
                results[seed][f"{path}\t{backend}"] = outcome
            times[backend] = [10] * len(seeds)
        programs[path] = {
            "sourceSHA256": hashlib.sha256(source).hexdigest(),
            "bytes": len(source),
            "targets": times,
        }
    (folder / "translation-times.json").write_text(
        json.dumps({"seeds": seeds, "programs": programs})
    )
    (folder / "determinism.json").write_text(json.dumps(results))


def scan(folder):
    return fixture_support.scan(folder, "o/r", commit="measured")


def opened(scans):
    changes, _ = engine.plan(scans, [])
    return engine.applied([], [(a, n, n) for n, a in enumerate(changes, 1)])


def test_refresh_adds_support_once_and_never_downgrades_unchanged_inputs(setup):
    assert not scan(setup)[0].findings
    write(setup, {A: [OK, REFUSED], B: [OK, OK]})
    for _ in range(2):
        fixtures.update(setup, fixtures.BASELINE)
    known = fixtures.baseline(fixtures.BASELINE)
    assert list(known) == [B, A]
    assert all(row["targets"] == ["cgl", "metal"] for row in known.values())
    (issue,) = scan(setup)[0].findings
    assert issue.key == "fixture-refusal/crossgl"
    assert issue.direct_evidence
    assert {"regression", "backend:crossgl"} <= set(issue.labels)
    assert "project.translate.cannot-lower" in issue.body
    assert f"translate {A} --backend metal" in issue.body
    assert B not in issue.body
    assert engine.plan(scan(setup), opened(scan(setup))) == ([], 0)


@pytest.mark.parametrize(
    "failure", ["source", "partial", "seeds", "shard", "unstable", "metadata", "crash"]
)
def test_failed_refresh_leaves_the_previous_file_intact(setup, failure):
    before = fixtures.BASELINE.read_bytes()
    if failure == "source":
        (setup / A).write_text("different")
    elif failure == "partial":
        write(setup, {A: [OK, OK]})
    elif failure == "crash":
        write(setup, {A: [OK, CRASH], B: [OK, OK]})
    elif failure == "seeds":
        write(setup, {A: [OK, OK], B: [OK, OK]}, ["0", "1"])
    elif failure == "metadata":
        path = setup / "translation-times.json"
        data = json.loads(path.read_text())
        del data["programs"][A]["targets"]["metal"]
        path.write_text(json.dumps(data))
    else:
        path = setup / "determinism.json"
        data = json.loads(path.read_text())
        if failure == "shard":
            del data["0"][f"{A}\tmetal"]
        else:
            data["0"][f"{A}\tmetal"] = REFUSED
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        fixtures.update(setup, fixtures.BASELINE)
    assert fixtures.BASELINE.read_bytes() == before


def test_changed_inputs_cannot_report_or_resolve_an_earlier_refusal(setup):
    write(setup, {A: [OK, REFUSED], B: [OK, REFUSED]})
    issues = opened(scan(setup))
    (setup / A).write_text("new source")
    assert not scan(setup)[0].findings
    write(setup, {A: [OK, REFUSED], B: [OK, REFUSED]})
    assert not scan(setup)[0].findings
    write(setup, {A: [OK, OK], B: [OK, REFUSED]})
    assert engine.plan(scan(setup), issues) == ([], 0)
    (setup / A).write_text(A)
    write(setup, {A: [OK, OK]})
    assert engine.plan(scan(setup), issues)[0][0].kind == "close"


def test_no_duplicate_for_crash_existing_refusal_or_untyped_rejection(setup):
    write(setup, {A: [CRASH, REJECTED], B: [OK, REFUSED]})
    assert not scan(setup)[0].findings
    write(setup, {A: [REFUSED, REFUSED], B: [REFUSED, REFUSED]})
    (issue,) = scan(setup)[0].findings
    assert len(items_of(issue.body)) == 3
    assert issue.weight == 3


def test_cli_uses_one_artifact_and_keeps_a_partial_issue_open(setup, monkeypatch):
    monkeypatch.setattr(cli.conformance, "SCOREBOARDS", setup)
    (setup / "commit.txt").write_text("sha")
    write(setup, {A: [REFUSED, REFUSED]})
    args = SimpleNamespace(repository="o/r", conformance=setup, allow_partial=False)
    scans = {s.name: s for s in cli._conformance(args)}
    assert scans["fixture-refusal"].commit == "sha"
    issues = opened([scans["fixture-refusal"]])
    write(setup, {A: [OK]})
    assert not engine.plan(scan(setup), issues)[0]
    write(setup, {A: [OK, OK]})
    assert engine.plan(scan(setup), issues)[0][0].kind == "close"


@pytest.mark.parametrize("copies", [0, 2])
def test_invalid_baseline_is_never_silently_replaced(setup, copies):
    before = fixtures.BASELINE.read_bytes() * copies
    fixtures.BASELINE.write_bytes(before)
    with pytest.raises(ValueError, match="Invalid support baseline"):
        fixtures.update(setup, fixtures.BASELINE)
    assert fixtures.BASELINE.read_bytes() == before


def test_checked_in_baseline_is_canonical():
    known = fixtures.baseline(fixtures.BASELINE)
    rows = {
        name: {**row, "states": dict.fromkeys(row["targets"])}
        for name, row in known.items()
    }
    assert fixtures.snapshot(rows, {}) == fixtures.BASELINE.read_text(encoding="utf-8")


def test_large_importer_regression_is_one_issue_until_all_routes_recover(
    setup, monkeypatch
):
    names = [f"examples/case_{n}.cgl" for n in range(1800)]
    baseline = {name: {"sourceSHA256": "a" * 64, "targets": ["cgl"]} for name in names}
    measured = {
        name: {"sourceSHA256": "a" * 64, "states": {"cgl": "project.refused"}}
        for name in names
    }
    monkeypatch.setattr(fixtures, "baseline", lambda path: baseline)
    monkeypatch.setattr(fixtures, "measured", lambda folder: measured)
    (issue,) = opened(scan(setup))
    assert len(issue.body) < 60_000
    assert items_of(issue.body) == {"source/crossgl"}
    assert "### Reproduce" in issue.body
    missing = measured.pop(names[0])
    for row in measured.values():
        row["states"]["cgl"] = None
    assert engine.plan(scan(setup), [issue]) == ([], 0)
    missing["states"]["cgl"] = None
    measured[names[0]] = missing
    assert engine.plan(scan(setup), [issue])[0][0].kind == "close"


@pytest.mark.parametrize(
    ("name", "language"),
    [
        ("kernel.cl", "opencl"),
        ("shader.cgl", "crossgl"),
        ("shader.hlsl", "hlsl"),
        ("shader.spvasm", "spirv"),
        ("shader.wgsl", "wgsl"),
        ("shader.frag", "glsl"),
        ("texture.webgl.frag", "webgl"),
        ("transform.webgl.vert", "webgl"),
    ],
)
def test_fixture_language_names_follow_the_registry_and_explicit_webgl_inputs(
    name, language
):
    fixtures.harness.source_extensions()
    assert fixture_support.source_language(name) == language


def test_missing_target_measurement_does_not_decide_a_regression(setup):
    write(setup, {A: [OK, REFUSED]})
    issues = opened(scan(setup))
    (issue,) = issues
    assert "backend:metal" in issue.labels
    path = setup / "translation-times.json"
    metadata = json.loads(path.read_text())
    metadata["programs"][A]["targets"]["metal"] = [1, None, 3]
    path.write_text(json.dumps(metadata))
    assert not scan(setup)[0].findings
    write(setup, {A: [OK, OK]})
    path.write_text(json.dumps(metadata))
    assert engine.plan(scan(setup), issues) == ([], 0)


def test_changed_or_missing_header_cannot_decide_an_unchanged_sources_issue(setup):
    (setup / A).write_text('#include "local.h"\n')
    header = setup / "examples/local.h"
    header.write_text("#define WIDTH 16")

    def capture(state):
        write(setup, {A: [OK, state], B: [OK, REFUSED]})
        path = setup / "translation-times.json"
        artifact = json.loads(path.read_text())
        artifact["programs"][A].update(fixtures.harness.fixture_metadata(setup, A))
        path.write_text(json.dumps(artifact))

    capture(OK)
    fixtures.update(setup, fixtures.BASELINE)
    original = fixtures.BASELINE.read_bytes()
    capture(REFUSED)
    opened_issues = opened(scan(setup))
    assert len(opened_issues) == 1
    header.write_text("#define WIDTH 32")
    # Both an older result and a fresh result on new header bytes are unsuitable.
    assert not scan(setup)[0].findings
    capture(REFUSED)
    assert not scan(setup)[0].findings
    capture(OK)
    assert engine.plan(scan(setup), opened_issues) == ([], 0)
    header.unlink()
    capture(OK)
    assert engine.plan(scan(setup), opened_issues) == ([], 0)
    with pytest.raises(ValueError, match="Missing inputs"):
        fixtures.update(setup, fixtures.BASELINE)
    assert fixtures.BASELINE.read_bytes() == original
    header.write_text("#define WIDTH 16")
    capture(OK)
    assert engine.plan(scan(setup), opened_issues)[0][0].kind == "close"


def test_cli_never_combines_source_hashes_and_translations_from_different_artifacts(
    setup, monkeypatch, capsys
):
    monkeypatch.setattr(cli.conformance, "SCOREBOARDS", setup)
    write(setup, {A: [OK, REFUSED]})
    other = setup / "another-run"
    other.mkdir()
    (setup / "translation-times.json").rename(other / "translation-times.json")
    args = SimpleNamespace(repository="o/r", conformance=setup, allow_partial=False)
    with pytest.raises(ValueError, match="one artifact"):
        cli._conformance(args)
    args.allow_partial = True
    names = {s.name for s in cli._conformance(args)}
    assert "fixture-refusal" not in names
    assert {"fixture-latency", "determinism"} <= names
    assert "::warning::Skipped fixture support" in capsys.readouterr().out
