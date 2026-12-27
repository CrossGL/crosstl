import json
import subprocess
import sys
import threading

import pytest

from . import determinism
from .determinism import (
    DEFAULT_SEEDS,
    ROOTS,
    differences,
    discover_inputs,
    results_by_seed,
    translate_result,
)

SHADER = """
shader Tiny {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

        void main(RWStructuredBuffer<float> output @binding(0)) {
            output[0] = 1.0;
        }
    }
}
"""


def test_every_root_contributes_inputs():
    inputs = discover_inputs()
    assert inputs == sorted(set(inputs))
    for root in ROOTS:
        assert any(path.startswith(root + "/") for path in inputs), root
    assert all(not path.startswith("demos/integrations/") for path in inputs)


def test_seeds_reach_the_workers():
    # The check has power only if the seeds really reorder string sets in the workers.
    names = ", ".join(repr(f"name{index}") for index in range(32))
    orders = set()
    for seed in DEFAULT_SEEDS:
        completed = subprocess.run(
            [sys.executable, "-c", f"print(list({{{names}}}))"],
            env=determinism._worker_environment(seed),
            capture_output=True,
            text=True,
            check=True,
        )
        orders.add(completed.stdout)
    assert len(orders) == len(DEFAULT_SEEDS)


def test_results_hash_outputs_and_refusals(tmp_path):
    shader = tmp_path / "tiny.cgl"
    shader.write_text(SHADER)
    first = translate_result(str(shader), "metal")
    assert first.startswith("ok ")
    assert translate_result(str(shader), "metal") == first
    refused = translate_result(str(tmp_path / "missing.cgl"), "metal")
    assert refused.startswith("error ")


def test_differences_name_each_disagreement():
    by_seed = {
        "0": {"a.cgl\tmetal": "ok 1", "b.cgl\tmetal": "ok 2", "c.cgl\tmetal": "ok 3"},
        "1": {"a.cgl\tmetal": "ok 1", "b.cgl\tmetal": "ok 9"},
    }
    assert differences(by_seed) == [
        "b.cgl -> metal: seed 0: ok 2, seed 1: ok 9",
        "c.cgl -> metal: seed 0: ok 3, seed 1: missing",
    ]


def test_workers_return_one_result_per_input_and_backend():
    # The full check runs in the conformance workflow's determinism job; this runs its worker protocol end to end.
    inputs = [path for path in discover_inputs() if path.endswith(".cgl")][:2]
    backends = ("metal", "opengl")
    by_seed = results_by_seed(inputs, backends, DEFAULT_SEEDS, jobs=2)
    for results in by_seed.values():
        assert sorted(results) == sorted(
            f"{path}\t{backend}" for path in inputs for backend in backends
        )
    assert differences(by_seed) == []


def test_seed_directory_supplies_the_mojo_importer():
    assert any(path.endswith(".mojo") for path in discover_inputs())


def test_workers_receive_requests_concurrently_and_report_in_seed_order(
    tmp_path, monkeypatch
):
    ready = threading.Barrier(4, timeout=10)

    def translate(command, **kwargs):
        request = json.loads(kwargs["input"])
        assert kwargs["timeout"] == determinism.WORKER_TIMEOUT_SECONDS
        ready.wait()
        cell = request["inputs"][0] + "\t" + request["backends"][0]
        return subprocess.CompletedProcess(
            command, 0, json.dumps({cell: kwargs["env"]["PYTHONHASHSEED"]})
        )

    monkeypatch.setattr(subprocess, "run", translate)
    report = tmp_path / "determinism.json"
    found = results_by_seed(
        ["a.cgl", "b.cgl"], ["cgl"], ["1", "0"], jobs=2, report=report
    )
    assert list(found) == ["1", "0"]
    assert (
        found == json.loads(report.read_text()) == {
            seed: {"a.cgl\tcgl": seed, "b.cgl\tcgl": seed} for seed in DEFAULT_SEEDS
        }
    )


@pytest.mark.parametrize(
    ("failure", "message"),
    [("timeout", "timed out"), ("exit", "exit 2"), ("missing", "incomplete")],
)
def test_failed_worker_still_fails_the_job_and_preserves_other_cells(
    tmp_path, monkeypatch, failure, message
):
    def translate(command, **kwargs):
        if kwargs["env"]["PYTHONHASHSEED"] == "1":
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            if failure == "exit":
                return subprocess.CompletedProcess(command, 2, "", "the error")
            return subprocess.CompletedProcess(command, 0, "{}")
        return subprocess.CompletedProcess(
            command, 0, json.dumps({"a.cgl\tcgl": "ok abc"})
        )

    monkeypatch.setattr(subprocess, "run", translate)
    report = tmp_path / "determinism.json"
    with pytest.raises(RuntimeError, match=f"seed 1 shard 0: .*{message}"):
        results_by_seed(["a.cgl"], ["cgl"], DEFAULT_SEEDS, jobs=1, report=report)
    assert json.loads(report.read_text()) == {"0": {"a.cgl\tcgl": "ok abc"}, "1": {}}


def test_typed_diagnostics_and_crashes_are_distinct_even_with_the_same_message(
    monkeypatch,
):
    import crosstl

    error = IndexError("same text")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(crosstl, "translate", fail)
    crash = translate_result("demo.cgl", "cgl")
    assert " crash <external>" in crash
    error.project_diagnostic_code = "project.translate.refused"
    refusal = translate_result("demo.cgl", "cgl")
    assert " refused project.translate.refused" in refusal
    assert crash.split()[:3] == refusal.split()[:3]
    (line,) = differences({"0": {"a.cgl\tcgl": crash}, "1": {"a.cgl\tcgl": refusal}})
    assert "crash IndexError" in line
    assert "refused IndexError project.translate.refused" in line


def test_cli_reports_a_difference_even_when_the_report_is_written(
    tmp_path, monkeypatch
):
    def shard(seed, inputs, backends, repository):
        return {"a.cgl\tcgl": "ok " + seed * 64}

    monkeypatch.setattr(determinism, "_run_shard", shard)
    path = tmp_path / "determinism.json"
    assert determinism.main(["--report", str(path), "--backends", "cgl", "a.cgl"]) == 1
    assert len(differences(json.loads(path.read_text()))) == 1
    with pytest.raises(SystemExit):
        determinism.main(["--seeds", "1,1"])
