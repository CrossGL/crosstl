"""Only repeated CPU costs on exactly measured inputs can change a fixture performance issue."""

import json
from types import SimpleNamespace

import pytest

from tools.tracker import __main__ as cli
from tools.tracker import engine, text
from tools.tracker.model import items_of
from tools.tracker.sources import fixture_latency

SEEDS = ["0", "1", "4242"]
PATH = (
    "demos/open-source-porting/cases/opencl-sdk-reduce/crosstl-out/vulkan/reduce.spvasm"
)
FAST = [40, 50, 200]
SLOW = [19_100, 21_000, 18_000]
MIXED = [19_000, 10_000, 9_999]


def measure(tmp_path, programs, seeds=SEEDS):
    path = tmp_path / "translation-times.json"
    path.write_text(json.dumps({"seeds": seeds, "programs": programs}))
    return fixture_latency.scan(path, "o/r", commit="measured")


def program(**targets):
    return {"bytes": 400135, "targets": targets}


def issued(scans):
    changes, _ = engine.plan(scans, [])
    return engine.applied([], [(a, n, n) for n, a in enumerate(changes, 1)])


def test_per_target_bands_have_a_stable_issue_and_local_reproduction(tmp_path):
    scans = measure(
        tmp_path, {PATH: program(cuda=SLOW, cgl=FAST, directx=[60_000] * 3)}
    )
    (finding,) = scans[0].findings
    assert finding.key == "fixture-latency/spirv"
    assert {"performance", "backend:spirv"} <= set(finding.labels)
    assert finding.weight == 2 and scans[0].commit == "measured"
    assert f"`{PATH}` (400,135 bytes)" in finding.body
    assert "`cuda` ≥10 s" in finding.body and "`directx` ≥60 s" in finding.body
    assert (
        "--seeds 0,1,4242 --backends cuda,directx --timings translation-times.json"
        in finding.body
    )
    jitter = measure(tmp_path, {PATH: program(directx=[62_000] * 3, cuda=[20_050] * 3)})
    assert engine.plan(jitter, issued(scans)) == ([], 0)


def test_a_single_outlier_or_unmeasured_target_does_not_open_or_close_an_issue(
    tmp_path,
):
    opened = issued(measure(tmp_path, {PATH: program(cuda=SLOW, directx=SLOW)}))
    for attempts in (
        program(cuda=MIXED, directx=FAST),
        program(cuda=FAST),
        program(cgl=FAST),
    ):
        scans = measure(tmp_path, {PATH: attempts})
        assert not scans[0].findings and engine.plan(scans, opened) == ([], 0)
    fewer = measure(
        tmp_path, {PATH: program(cuda=FAST[:2], directx=FAST[:2])}, SEEDS[:2]
    )
    assert engine.plan(fewer, opened) == ([], 0)
    (closed,) = engine.plan(
        measure(tmp_path, {PATH: program(cuda=FAST, directx=FAST)}), opened
    )[0]
    assert closed.kind == "close"


@pytest.mark.parametrize(
    "bad", [[1, 2], [1, 2, -3], [0, 1, None], [1, 2, True], "12000", []]
)
def test_an_invalid_timing_is_never_positive_evidence(tmp_path, bad):
    with pytest.raises(ValueError, match="Invalid fixture timing"):
        measure(tmp_path, {PATH: program(cuda=bad)})


def test_cli_timing_report_is_independent_of_determinism_results(
    tmp_path, monkeypatch, capsys
):
    programs = {"tests/fixtures/demo file.cgl": program(webgl=SLOW)}
    measure(tmp_path, programs)
    (tmp_path / "determinism.json").write_text("{")
    monkeypatch.setattr(cli.conformance, "SCOREBOARDS", tmp_path)
    args = SimpleNamespace(repository="o/r", conformance=tmp_path, allow_partial=True)
    scans = {s.name: s for s in cli._conformance(args)}
    (issue,) = scans["fixture-latency"].findings
    assert "backend:crossgl" in issue.labels
    assert "-- 'tests/fixtures/demo file.cgl'" in issue.body
    assert "::warning::Skipped determinism" in capsys.readouterr().out


def test_large_slowdown_requires_the_entire_affected_source_inventory(
    tmp_path, monkeypatch
):
    names = [f"examples/sample_{i}.cgl" for i in range(1700)]
    monkeypatch.setattr(fixture_latency.harness, "discover_inputs", lambda: names)
    opened = issued(measure(tmp_path, {name: program(cgl=SLOW) for name in names}))
    (issue,) = opened
    assert len(issue.body) < text.BODY_LIMIT and len(items_of(issue.body)) == 1
    incomplete = measure(tmp_path, {name: program(cgl=FAST) for name in names[:-1]})
    assert engine.plan(incomplete, opened) == ([], 0)
    full = measure(tmp_path, {name: program(cgl=FAST) for name in names})
    assert engine.plan(full, opened)[0][0].kind == "close"


def test_unresolved_include_cannot_make_a_slow_translation_appear_fast(tmp_path):
    opened = issued(measure(tmp_path, {PATH: program(cuda=SLOW)}))
    incomplete = dict(program(cuda=FAST), includesSHA256=None)
    assert engine.plan(measure(tmp_path, {PATH: incomplete}), opened) == ([], 0)
