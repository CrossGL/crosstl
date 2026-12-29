"""The CLI limits validation and native work independently of cached execution verdicts."""

from dataclasses import replace

import pytest

from tools.coverage import __main__ as cli
from tools.coverage import (
    executed,
    execution,
    features,
    linking,
    lowering,
    report,
    runner,
    validators,
)

from .execution_cases import fake_harness, hlsl_result


@pytest.mark.parametrize("direction", ["input", "output"])
def test_cli_limits_native_and_link_workers_without_changing_cached_results(
    monkeypatch, tmp_path, direction
):
    case = replace(hlsl_result(), direction=direction)
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    monkeypatch.delenv(executed.EXECUTIONS, raising=False)
    monkeypatch.setattr(features, "load", lambda *a, **kw: [case.feature])
    monkeypatch.setattr(validators, "version", lambda name: "1")
    monkeypatch.setattr(validators, "command", lambda name: (name,))
    monkeypatch.setattr(validators, "available", lambda *a: True)
    monkeypatch.setattr(lowering, "can_lower", lambda *a: True)
    calls = []
    run_pass = execution._pass

    def validate(jobs, workers=None, keep=None):
        assert jobs == [(case.feature, direction, "hlsl")]
        calls.append(("validate", workers))
        return [case]

    def native(language, items, runtimes, root, workers, via_spirv):
        assert language == "hlsl" and not via_spirv
        calls.append(("execute", workers))
        return run_pass(language, items, runtimes, root, workers, via_spirv)

    def link(results, workers=4):
        calls.append(("link", workers))
        return results, [], []

    monkeypatch.setattr(runner, "run", validate)
    monkeypatch.setattr(execution, "_pass", native)
    monkeypatch.setattr(linking, "run", link)
    output = tmp_path / "report.json"

    def run(jobs):
        calls.clear()
        assert (
            cli.main(
                [
                    "run",
                    "--backend",
                    "hlsl",
                    "--direction",
                    direction,
                    "--execute",
                    "--runtimes",
                    "d3d12-warp",
                    "--jobs",
                    str(jobs),
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        row = next(
            r for r in report.load(output)["backends"] if r["language"] == "hlsl"
        )
        assert row["direction"] == direction and row["executed"] == 1
        assert row["features"][0]["runtime"] == "d3d12-warp"
        return row

    baseline = run(1)
    assert calls == [("validate", 1), ("execute", 1), ("link", 1)]
    monkeypatch.setenv(executed.EXECUTIONS, str(tmp_path / "executions"))
    assert run(3) == baseline
    assert calls == [("validate", 3), ("execute", 3), ("link", 3)]
    assert run(7) == baseline
    assert calls == [("validate", 7), ("link", 4)]
