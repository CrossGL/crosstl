"""Keep one reproducible report per kind of unstable output or recurring crash site."""

import json
from types import SimpleNamespace

import pytest

from tools.tracker import __main__ as cli
from tools.tracker import artifacts, engine, text
from tools.tracker.model import items_of
from tools.tracker.sources import determinism

SEEDS = ("0", "1", "4242")
A = "tests/fixtures/demo file.cgl\tdirectx"
B = "examples/second.cgl\tdirectx"
OK = "ok " + "a" * 64
CHANGED = "ok " + "b" * 64
REFUSED = f"error Refused {'c' * 64} refused project.translate.unsupported"
REJECTED = f"error ValueError {'d' * 64} rejected crosstl/backend/Metal/parser.py:parse"
CRASH = f"error IndexError {'e' * 64} crash crosstl/backend/Metal/parser.py:parse"


def write(folder, data):
    path = folder / "determinism.json"
    path.write_text(json.dumps(data))
    return path


def measure(tmp_path, first, second=None, third=None):
    batches = (
        first,
        second if second is not None else first,
        third if third is not None else first,
    )
    path = write(tmp_path, dict(zip(SEEDS, batches)))
    return determinism.scan(path, "o/r", "commit")


def issued(scans):
    actions, _ = engine.plan(scans, [])
    return engine.applied([], [(a, n, n) for n, a in enumerate(actions, 1)])


def test_report_distinguishes_output_diagnostics_and_refusal_changes(tmp_path):
    diagnostic = "tests/fixtures/sample.metal\tcgl"
    changed = "examples/case.cgl\tvulkan"
    baseline = {A: OK, B: OK, diagnostic: REFUSED, changed: OK}
    delta = {A: CHANGED, B: CHANGED, diagnostic: REFUSED + "-other", changed: REFUSED}
    scans = measure(tmp_path, baseline, delta)
    findings = {f.key: f for f in scans[0].findings}
    assert scans[0].commit == "commit"
    assert set(findings) == {
        "determinism/output/directx",
        "determinism/diagnostic/cgl",
        "determinism/outcome/vulkan",
    }
    output = findings["determinism/output/directx"]
    assert output.weight == 2
    assert output.direct_evidence
    assert not findings["determinism/diagnostic/cgl"].direct_evidence
    assert {"backend:hlsl", "priority:high", "conformance"} <= set(output.labels)
    assert "--seeds 0,1,4242 --backends directx --" in output.body
    assert "backend:crossgl" in findings["determinism/diagnostic/cgl"].labels
    assert "backend:spirv" in findings["determinism/outcome/vulkan"].labels
    assert engine.plan(measure(tmp_path, baseline, delta), issued(scans)) == ([], 0)


def test_consistent_refusals_and_deliberate_rejections_are_not_crashes(tmp_path):
    assert not measure(tmp_path, {A: REFUSED, B: REJECTED})[0].findings
    variants = {
        f"examples/example.metal\t{target}": CRASH
        for target in ("cgl", "metal", "wgsl")
    }
    scans = measure(tmp_path, variants)
    (finding,) = scans[0].findings
    assert finding.key.startswith("determinism/crash/")
    assert finding.direct_evidence
    assert "IndexError" in finding.title and "parser.py:parse" in finding.title
    assert {"priority:high", "area:frontend"} <= set(finding.labels)
    assert (
        "PYTHONHASHSEED=0 python -m crosstl translate examples/example.metal"
        in finding.body
    )
    assert len(items_of(finding.body)) == 3
    # The site owns the issue even if the message changes.
    followup = {
        key: value.replace("e" * 64, "a" * 64) for key, value in variants.items()
    }
    (action,) = engine.plan(measure(tmp_path, followup), issued(scans))[0]
    assert (action.key, action.kind) == (finding.key, "edit")


def test_an_external_exception_is_reported_without_filing_precedence(tmp_path):
    external = CRASH.rsplit(" ", 1)[0] + " <external>"
    (finding,) = measure(tmp_path, {A: external})[0].findings
    assert not finding.direct_evidence


def test_incomplete_shard_or_narrower_seed_set_cannot_close_an_issue(tmp_path):
    scans = measure(tmp_path, {A: OK}, {A: CHANGED})
    opened = issued(scans)
    partial = measure(tmp_path, {A: OK, B: OK}, {B: OK})
    assert engine.plan(partial, opened) == ([], 0)
    path = write(tmp_path, {"0": {A: OK}, "1": {A: OK}})
    assert engine.plan(determinism.scan(path, "o/r"), opened) == ([], 0)
    replacement = measure(tmp_path, {A: OK, B: OK}, {B: CHANGED})
    (edit,) = engine.plan(replacement, opened)[0]
    assert edit.kind == "edit" and "second.cgl" in edit.body
    assert len(items_of(edit.body)) == 2
    (closed,) = engine.plan(measure(tmp_path, {A: OK, B: OK}), opened)[0]
    assert closed.kind == "close"


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"0": {A: OK}},
        {"0": {}, "1": {}},
        {"0": {A: OK}, "1": {A: "ok"}},
        {"0": {A: OK}, "bad": {A: CHANGED}},
        {"0": {"../file\tcgl": OK}, "1": {"../file\tcgl": CHANGED}},
        {"0": {"file.cgl\tunknown": OK}, "1": {"file.cgl\tunknown": OK}},
    ],
)
def test_invalid_measurements_never_open_or_clear_issues(tmp_path, data):
    path = write(tmp_path, data)
    with pytest.raises(ValueError):
        determinism.scan(path, "o/r")


def test_large_crash_group_needs_a_complete_target_inventory(tmp_path, monkeypatch):
    programs = [f"examples/program_{i}.metal" for i in range(1700)]
    monkeypatch.setattr(determinism.harness, "discover_inputs", lambda: programs)
    cells = [f"{path}\tcgl" for path in programs]
    opened = issued(measure(tmp_path, dict.fromkeys(cells, CRASH)))
    (issue,) = opened
    assert len(issue.body) < text.BODY_LIMIT
    assert "### Reproduce" in issue.body and "### Done when" in issue.body
    assert engine.plan(measure(tmp_path, dict.fromkeys(cells[:-1], OK)), opened) == (
        [],
        0,
    )
    (close,) = engine.plan(measure(tmp_path, dict.fromkeys(cells, OK)), opened)[0]
    assert close.kind == "close"


def test_failed_run_with_only_hash_seed_artifact_is_collected(
    tmp_path, monkeypatch, capsys
):
    class Runs:
        def completed_runs(self, workflow, event, count):
            return (
                [{"id": 7, "head_sha": "sha", "conclusion": "failure"}]
                if event == "push"
                else []
            )

        def download(self, run, pattern, folder):
            from fnmatch import fnmatch

            assert run == 7 and fnmatch("conformance-ci-determinism", pattern)
            folder.mkdir()
            write(folder, {"0": {A: OK}, "1": {A: CHANGED}})
            return True

    source = next(s for s in artifacts.SOURCES if s.name == "conformance")
    artifacts.newest(source, Runs(), tmp_path)
    folder = tmp_path / "conformance"
    args = SimpleNamespace(conformance=folder, repository="o/r", allow_partial=True)
    monkeypatch.setattr(cli.conformance, "SCOREBOARDS", tmp_path)
    checks = {s.name: s for s in cli._conformance(args)}
    assert checks["determinism"].commit == "sha"
    assert checks["determinism"].findings[0].key == "determinism/output/directx"
    write(folder, {"0": {A: OK}})
    (baseline,) = cli._conformance(args)
    assert baseline.name == "conformance"
    assert "::warning::Skipped determinism" in capsys.readouterr().out


def test_two_surviving_seeds_can_prove_a_difference_but_cannot_clear_one(tmp_path):
    scans = measure(tmp_path, {}, {A: CHANGED}, {A: OK})
    (finding,) = scans[0].findings
    assert finding.key == "determinism/output/directx"
    assert "seed 1: ok" in finding.body and "seed 0: ok" not in finding.body
    assert not scans[0].observed
    assert engine.plan(measure(tmp_path, {A: OK}), issued(scans))[0][0].kind == "close"
