"""Corpus timing accounts for every process in a multi-entry translation."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from .corpus import run, worker
from .corpus.manifest import Unit

POSIX = pytest.mark.skipif(os.name != "posix", reason="requires child CPU times")


def unit_in(root):
    source = root / "two.cu"
    source.write_text(
        "__global__ void triple(int* values) { values[0] *= 3; }\n"
        "__global__ void twice(int* values) { values[0] *= 2; }\n"
    )
    return Unit("batch", "cuda", "tuning", source.name, "", ("compute",), source)


def test_cli_entry_worker_count_is_positive_and_opt_in(tmp_path):
    args = ["--output", str(tmp_path)]
    assert run.parse_arguments(args).entry_workers == 1
    with pytest.raises(SystemExit):
        run.parse_arguments([*args, "--entry-workers", "0"])
    unit = unit_in(tmp_path)
    assert "entryWorkers" not in run.translation_job(unit, "glsl", tmp_path)
    assert "entryWorkers" not in run.translation_job(
        unit, "hlsl", tmp_path, entry_workers=2
    )


@pytest.mark.parametrize("failure", [False, True])
def test_cpu_time_includes_child_user_and_system_time(tmp_path, monkeypatch, failure):
    def translate(*args, **options):
        assert options["max_workers"] == 3
        if failure:
            raise ValueError("example")
        return [SimpleNamespace(code="void main() {}", entry_point=None)]

    times = iter([(20, 9), (22, 9.5)])

    def usage():
        user, system = next(times)
        return SimpleNamespace(children_user=user, children_system=system)

    monkeypatch.setattr(worker.os, "times", usage)
    monkeypatch.setattr(worker.time, "process_time", iter([1.0, 1.25]).__next__)
    job = run.translation_job(unit_in(tmp_path), "glsl", tmp_path, entry_workers=3)
    result = worker.translate_job(job, translate)
    assert result["status"] == ("translator-error" if failure else "translated")
    assert result["cpuSeconds"] == 2.75


@POSIX
def test_resume_replaces_serial_result_and_keeps_all_entries(tmp_path):
    journal = tmp_path / "journal"
    job = run.translation_job(unit_in(tmp_path), "glsl", tmp_path, entry_workers=2)
    journal.write_text(json.dumps({"id": job["id"], "status": "refused"}) + "\n")
    result = run.translate_all([job], 1, 120, journal=journal)[job["id"]]
    assert result["status"] == "translated"
    assert result["entryWorkers"] == 2
    assert result["seconds"] > 0 and result["cpuSeconds"] > 0
    entries = result["entryArtifacts"]
    assert [e["entry"] for e in entries] == ["triple", "twice"]
    assert all("void main()" in Path(e["artifact"]).read_text() for e in entries)
    assert result.pop("id") == job["id"]
    assert run.load_translations(journal) == {job["id"]: result}
    assert run.translate_all([job], 1, 120, journal=journal) == {job["id"]: result}
    assert len(journal.read_text().splitlines()) == 2


@pytest.mark.parametrize("repeat", ["translated", "worker-crash", "refused"])
def test_recheck_keeps_entry_workers_and_requires_a_success_to_improve_time(
    tmp_path, repeat
):
    unit = unit_in(tmp_path)
    calls = []

    class Again:
        def __init__(self, timeout):
            pass

        def translate(self, job):
            calls.append(job["entryWorkers"])
            return {"status": repeat, "seconds": 1.0, "cpuSeconds": 2.5}

        def stop(self):
            pass

    record = {
        "cell": run.cell_id(unit, "glsl"),
        "language": unit.language,
        "feasibility": "feasible",
        "target": "glsl",
        "entryWorkers": 3,
        "seconds": 5.0,
        "cpuSeconds": 6.0,
        "outcome": "usable",
    }
    budgets = {"maxSeconds": {"cuda": 2.0}}
    assert run.time_again([record], [unit], tmp_path, budgets, 120, Again) == 1
    assert calls == [3, 3]
    assert (record["seconds"], record["cpuSeconds"]) == (
        (1.0, 2.5) if repeat == "translated" else (5.0, 6.0)
    )


@POSIX
def test_worker_stops_the_process_group_on_timeout(tmp_path, monkeypatch):
    child = run.Worker(timeout=120)
    child._start()
    pid = child.child.pid
    assert os.getpgid(pid) == pid and pid != os.getpgrp()
    calls = []
    kill = os.killpg

    def stop(group, sig):
        calls.append(group)
        return kill(group, sig)

    def timeout(**options):
        raise run.queue.Empty

    try:
        monkeypatch.setattr(run.os, "killpg", stop)
        monkeypatch.setattr(child.lines, "get", timeout)
        result = child.translate(
            run.translation_job(unit_in(tmp_path), "glsl", tmp_path, entry_workers=2)
        )
        assert result["status"] == "timeout"
        assert calls == [pid]
        assert child.child is None
    finally:
        child.stop()
