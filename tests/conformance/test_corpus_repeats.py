"""A second timing can improve a cell. Ending that pass cannot discard one."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from .corpus import run
from .corpus.manifest import Unit

MEDIAN = {"p50Seconds": {"cuda": 1}}


def inputs(root, seconds):
    units = []
    records = []
    for index, value in enumerate(seconds):
        path = root / f"unit{index}.cu"
        unit = Unit("batch", "cuda", "tuning", path.name, "", ("compute",), path)
        units.append(unit)
        records.append(
            dict(
                cell=run.cell_id(unit, "hlsl"),
                language="cuda",
                target="hlsl",
                feasibility="feasible",
                outcome="usable",
                seconds=value,
                cpuSeconds=value,
            )
        )
    return units, records


class Timings:
    def __init__(self, readings):
        self.readings = readings
        self.calls = []
        self.stopped = False

    def __call__(self, timeout):
        return self

    def translate(self, job):
        name = Path(job["source"]).stem
        self.calls.append(name)
        seconds = self.readings[name]
        return dict(status="translated", seconds=seconds, cpuSeconds=seconds)

    def stop(self):
        self.stopped = True


def test_recheck_median_nearest_first_keeps_every_cell(tmp_path):
    units, records = inputs(tmp_path, (200, 90, 1.5, 1.1, 0.3))
    worker = Timings({"unit3": 0.9, "unit2": 1.0})
    assert run.time_again(records, units, tmp_path, MEDIAN, 300, worker) == 2
    assert worker.calls == ["unit3", "unit3", "unit2"]  # Includes the warm-up.
    assert worker.stopped
    assert [row["seconds"] for row in records] == [200, 90, 1, 0.9, 0.3]
    measured = run.summarize(records, 300)["latency"]["cuda"]
    assert measured["cells"] == 5
    assert measured["p50Seconds"] == 1
    assert measured["p95Seconds"] == measured["p95CpuSeconds"] == 200


def test_cpu_tail_must_still_run_when_median_recovers(tmp_path):
    units, records = inputs(tmp_path, (0.8, 1.1, 20, 30))
    budgets = {**MEDIAN, "p95CpuSeconds": {"cuda": 10}}
    worker = Timings({"unit2": 0.9, "unit3": 16})
    assert run.time_again(records, units, tmp_path, budgets, 300, worker) == 2
    assert Counter(worker.calls[1:]) == {"unit2": 1, "unit3": 1}
    failures = run.check_budgets(run.summarize(records, 300), budgets)
    assert len(failures) == 1 and "CPU p95" in failures[0]


def test_each_source_language_must_recover_separately(tmp_path):
    units, records = inputs(tmp_path, (0.1, 1.1, 8, 1.2, 2, 3))
    for record in records[3:]:
        record["language"] = "glsl"
    budgets = {"p50Seconds": {"cuda": 1, "glsl": 0.5}}
    worker = Timings({"unit1": 0.9, "unit3": 0.45, "unit4": 0.4})
    assert run.time_again(records, units, tmp_path, budgets, 300, worker) == 3
    assert worker.calls[1:] == ["unit1", "unit3", "unit4"]
    assert run.check_budgets(run.summarize(records, 300), budgets) == []
    assert [row["seconds"] for row in records] == [0.1, 0.9, 8, 0.45, 0.4, 3]


def test_different_outcome_does_not_count_toward_recovery(tmp_path):
    units, records = inputs(tmp_path, (0.3, 1.1, 2.5))
    records[1].update(outcome="refused", diagnosticCode="CGL_123")
    worker = Timings({"unit1": 0.4, "unit2": 0.9})
    assert run.time_again(records, units, tmp_path, MEDIAN, 300, worker) == 2
    assert [row["seconds"] for row in records] == [0.3, 1.1, 0.9]
    assert run.check_budgets(run.summarize(records, 300), MEDIAN) == []


@pytest.mark.parametrize("outcome", ["timeout", "worker-crash"])
def test_missing_time_cannot_make_the_median_pass(tmp_path, outcome):
    units, records = inputs(tmp_path, (0.2, 1.5, 2))
    records[0]["outcome"] = outcome
    worker = Timings({"unit1": 0.9, "unit2": 1.1})
    assert run.time_again(records, units, tmp_path, MEDIAN, 300, worker) == 2
    summary = run.summarize(records, 300)
    assert summary["latency"]["cuda"]["maxSeconds"] == 300
    assert run.check_budgets(summary, MEDIAN)


@pytest.mark.parametrize("available", [0, 1, 2])
def test_deadline_keeps_the_original_failures(tmp_path, monkeypatch, available):
    units, records = inputs(tmp_path, (1.1, 2, 3, 4, 5))
    worker = Timings({"unit0": 0.5})
    # Room for no work, just the warm-up, or the warm-up and one repeat.
    monkeypatch.setattr(
        run, "time", SimpleNamespace(perf_counter=lambda: len(worker.calls))
    )
    repeated = run.time_again(
        records, units, tmp_path, MEDIAN, 300, worker, deadline=available
    )
    assert repeated == max(0, available - 1)
    assert len(worker.calls) == available
    assert worker.stopped == bool(available)
    assert [r["seconds"] for r in records] == [0.5 if repeated else 1.1, 2, 3, 4, 5]
    assert run.check_budgets(run.summarize(records, 300), MEDIAN)


def test_repeat_deadline_is_opt_in_and_positive(tmp_path):
    args = ["--output", str(tmp_path)]
    assert run.parse_arguments(args).repeat_until_seconds is None
    with pytest.raises(SystemExit):
        run.parse_arguments([*args, "--repeat-until-seconds", "0"])
