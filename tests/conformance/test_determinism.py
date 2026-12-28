import hashlib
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


def test_workers_return_one_result_per_input_and_backend(tmp_path):
    # The full check runs in the conformance workflow's determinism job; this runs its worker protocol end to end.
    inputs = [path for path in discover_inputs() if path.endswith(".cgl")][:2]
    backends = ("metal", "opengl")
    timings = tmp_path / "translation-times.json"
    by_seed = results_by_seed(inputs, backends, DEFAULT_SEEDS, jobs=2, timings=timings)
    recorded = json.loads(timings.read_text())
    assert recorded["seeds"] == list(DEFAULT_SEEDS)
    assert [(item["seed"], item["shard"]) for item in recorded["workerImports"]] == [
        (seed, shard) for seed in DEFAULT_SEEDS for shard in range(2)
    ]
    assert all(item["cpuMs"] >= 0 for item in recorded["workerImports"])
    for path in inputs:
        entry = recorded["programs"][path]
        assert entry["bytes"] == (determinism.REPOSITORY / path).stat().st_size
        assert set(entry["targets"]) == set(backends)
        assert all(
            len(times) == len(DEFAULT_SEEDS) for times in entry["targets"].values()
        )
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
        seed = kwargs["env"]["PYTHONHASHSEED"]
        reply = {"importMs": 12_000 + int(seed), "cells": {cell: [seed, 10]}}
        return subprocess.CompletedProcess(command, 0, json.dumps(reply))

    monkeypatch.setattr(subprocess, "run", translate)
    report = tmp_path / "determinism.json"
    timings = tmp_path / "translation-times.json"
    found = results_by_seed(
        ["a.cgl", "b.cgl"], ["cgl"], ["1", "0"], jobs=2, report=report, timings=timings
    )
    assert json.loads(timings.read_text())["workerImports"] == [
        {"seed": seed, "shard": shard, "cpuMs": 12_000 + int(seed)}
        for seed in ("1", "0")
        for shard in range(2)
    ]
    assert list(found) == ["1", "0"]
    assert (
        found == json.loads(report.read_text()) == {
            seed: {"a.cgl\tcgl": seed, "b.cgl\tcgl": seed} for seed in DEFAULT_SEEDS
        }
    )


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("timeout", "timed out"),
        ("exit", "exit 2"),
        ("missing", "incomplete"),
        ("malformed", "incomplete"),
    ],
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
            if failure == "malformed":
                reply = {"importMs": False, "cells": {"a.cgl\tcgl": ["ok abc", 11]}}
                return subprocess.CompletedProcess(command, 0, json.dumps(reply))
            return subprocess.CompletedProcess(command, 0, "{}")
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps({"importMs": 123, "cells": {"a.cgl\tcgl": ["ok abc", 11]}}),
        )

    monkeypatch.setattr(subprocess, "run", translate)
    report = tmp_path / "determinism.json"
    timings = tmp_path / "translation-times.json"
    with pytest.raises(RuntimeError, match=f"seed 1 shard 0: .*{message}"):
        results_by_seed(
            ["a.cgl"], ["cgl"], DEFAULT_SEEDS, jobs=1, report=report, timings=timings
        )
    timing_data = json.loads(timings.read_text())
    assert timing_data["workerImports"] == [{"seed": "0", "shard": 0, "cpuMs": 123}]
    assert timing_data["programs"] == {}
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
        return 12_000, {"a.cgl\tcgl": ("ok " + seed * 64, 45)}

    monkeypatch.setattr(determinism, "_run_shard", shard)
    path = tmp_path / "determinism.json"
    assert determinism.main(["--report", str(path), "--backends", "cgl", "a.cgl"]) == 1
    assert len(differences(json.loads(path.read_text()))) == 1
    with pytest.raises(SystemExit):
        determinism.main(["--seeds", "1,1"])


def test_cpu_time_cannot_change_a_translation_result(monkeypatch):
    import crosstl

    # Resolve the lazy public entry point exactly once. Its load alone exceeds the slow-fixture limit.
    clock = 0

    def load(name):
        nonlocal clock
        assert name == "translate"
        clock += 12_000_000_000

        def translate(path, backend):
            nonlocal clock
            clock += 99_000_000_000 if backend == "cgl" else 1_000_000
            return "same"

        return translate

    monkeypatch.delitem(vars(crosstl), "translate", raising=False)
    monkeypatch.setattr(crosstl, "__getattr__", load)
    monkeypatch.setattr(determinism.time, "process_time_ns", lambda: clock)
    load_ms, results = determinism.run_worker(["test.cgl"], ["cgl", "metal"])
    assert load_ms == 12_000
    same = "ok " + hashlib.sha256(b"same").hexdigest()
    assert results == {
        "test.cgl\tcgl": (same, 99_000),
        "test.cgl\tmetal": (same, 1),
    }


def test_a_missing_worker_time_never_becomes_a_zero(tmp_path):
    path = tmp_path / "translation-times.json"
    (tmp_path / "demo.cgl").write_bytes(b"abc")
    determinism._timings(
        path,
        tmp_path,
        ("1", "0"),
        {
            "demo.cgl\tcgl": {"0": 2},
            "demo.cgl\tdirectx": {"0": 3, "1": 17},
            "demo.cgl\topengl": {"0": 1, "1": 2},
            "demo.cgl\tmetal": {"0": 2, "1": 2},
        },
        {
            seed: {
                "demo.cgl\tdirectx": "ok abc",
                "demo.cgl\topengl": "error IndexError abc crash <external>",
                "demo.cgl\tmetal": "ok " + seed,
            }
            for seed in ("1", "0")
        },
        [],
    )
    assert json.loads(path.read_text()) == {
        "seeds": ["1", "0"],
        "workerImports": [],
        "programs": {
            "demo.cgl": {
                "bytes": 3,
                "sourceSHA256": hashlib.sha256(b"abc").hexdigest(),
                "targets": {"directx": [17, 3]},
            }
        },
    }


def test_fixture_headers_use_portable_paths_and_guard_cycles(tmp_path):
    profiles = []
    for checkout in ("a", "b"):
        root = tmp_path / checkout
        root.mkdir()
        (root / "program.metal").write_text('#include "first.h"\n')
        (root / "first.h").write_text('#include "second.h"\n')
        (root / "second.h").write_text('#include "first.h"\n#define WIDTH 3\n')
        profiles.append(determinism.fixture_metadata(root, "program.metal"))
    assert profiles[0] == profiles[1]
    assert profiles[0]["includesSHA256"]
    (root / "second.h").write_text('#include "first.h"\n#define WIDTH 4\n')
    current = determinism.fixture_metadata(root, "program.metal")
    assert current["sourceSHA256"] == profiles[0]["sourceSHA256"]
    assert current["includesSHA256"] != profiles[0]["includesSHA256"]


@pytest.mark.parametrize("operand", ['"missing.h"', '"../external.h"', "LOCAL_HEADER"])
def test_unknown_or_out_of_tree_headers_cannot_supply_evidence(tmp_path, operand):
    root = tmp_path / "repo"
    root.mkdir()
    (tmp_path / "external.h").write_text("#define SIZE 3")
    (root / "program.hlsl").write_text(f"#include {operand}\n")
    assert determinism.fixture_metadata(root, "program.hlsl")["includesSHA256"] is None
    assert determinism.fixture_metadata(root, "../external.h") is None


def test_symlink_to_external_header_is_not_followed(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    external = tmp_path / "outside.h"
    external.write_text("#define WIDTH 16")
    (root / "program.metal").write_text('#include "local.h"\n')
    try:
        (root / "local.h").symlink_to(external)
    except OSError:
        pytest.skip("Symlinks unavailable")
    assert determinism.fixture_metadata(root, "program.metal")["includesSHA256"] is None
