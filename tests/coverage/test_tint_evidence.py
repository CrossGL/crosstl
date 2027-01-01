"""A WGSL validation receipt should survive a cache hit and distinguish a Naga extension."""

from dataclasses import replace

import pytest

from tools.coverage import pairs, report, runner, validators, wgsl_samples
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _abs(language):
    scalar = Type("float")
    return Feature(
        language, "function", "abs", Signature(scalar, (Param(scalar),)), crossgl="abs"
    )


def _run(route):
    if route == "pair":
        return pairs.run_pair(_abs("glsl"), "glsl", "wgsl", _abs("wgsl"))
    run = runner.run_input if route == "input" else runner.run_output
    return run(_abs("wgsl"), "wgsl")


@pytest.mark.parametrize("route", ["input", "output", "pair"])
@pytest.mark.parametrize(
    "tint", [(True, True), (True, False), (False, True), (False, False)]
)
def test_both_programs_must_pass_tint(monkeypatch, route, tint):
    calls = []

    def check(command, _folder):
        calls.append(command[0])
        return validators.Verdict(True)

    checks = iter(tint)
    monkeypatch.setattr(validators, "command", lambda name: (name,))
    monkeypatch.setattr(validators, "run", check)
    monkeypatch.setattr(validators, "_uses_naga_extension", lambda _: not next(checks))
    monkeypatch.setattr(runner, "lower", lambda *_: ("abs", ""))
    monkeypatch.setattr(runner, "_verdicts", None)
    result = _run(route)
    assert calls == [
        tool for dual in tint for tool in (("naga", "tint") if dual else ("naga",))
    ]
    assert result.outcome == "supported" and result.validator == "naga"
    assert report._verdict(result).get("validation_target") == (
        "tint" if all(tint) else None
    )
    for changed in (
        replace(result, validator="other"),
        replace(result, outcome="wrong"),
        replace(result, validation_timeout="naga"),
    ):
        assert "validation_target" not in report._verdict(changed)


def test_the_verdict_cache_preserves_actual_tint_calls(monkeypatch, tmp_path):
    calls = []

    def record(command, _folder):
        calls.append(command[0])
        return validators.Verdict(True, "diagnostic")

    monkeypatch.setattr(validators, "command", lambda name: (name,))
    monkeypatch.setattr(validators, "run", record)
    monkeypatch.setattr(runner, "_checker", lambda *_: "same tools")
    monkeypatch.setattr(runner, "_verdicts", str(tmp_path))

    def check(source):
        return runner._validated("wgsl", source, "compute")

    source = "@compute @workgroup_size(1) fn main() {}"
    accepted = check(source)
    assert accepted.accepted and accepted.via_tint
    assert check(source) == accepted
    assert calls == ["naga", "tint"]
    # A status from before checker-specific evidence cannot prove a second pass.
    (path,) = tmp_path.iterdir()
    path.write_text("1\ndiagnostic")
    ordinary = check(source)
    assert ordinary.accepted and not ordinary.via_tint
    extension = "enable wgpu_ray_query;\n" + source
    assert check(extension) == check(extension) == ordinary
    assert calls == ["naga", "tint", "naga"]


@pytest.mark.parametrize("route", ["input", "output", "pair"])
@pytest.mark.parametrize("compiler", ["naga", "tint"])
@pytest.mark.parametrize("native", [True, False])
def test_only_the_interrupted_compiler_reports_a_timeout(
    monkeypatch, route, compiler, native
):
    seen = []

    def check(command, _folder):
        seen.append(command[0])
        if command[0] == compiler and seen.count(compiler) == (1 if native else 2):
            # The wrapper may name node. Classify by the operation, never its log.
            return validators.Verdict(False, "worker timed out", timed_out=True)
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "command", lambda name: (name,))
    monkeypatch.setattr(validators, "run", check)
    monkeypatch.setattr(runner, "lower", lambda *_: ("abs", ""))
    monkeypatch.setattr(runner, "_verdicts", None)
    result = _run(route)
    assert result.outcome == ("untested" if native else "wrong")
    assert result.validator == ("" if native else "naga")
    assert seen[-1] == result.validation_timeout == compiler
    assert report._score([result]) == report._score(
        [replace(result, validation_timeout="")]
    )
    item = report._verdict(result)
    assert report.timed_out({"language": "wgsl", "validator": "naga"}, item) == compiler
    assert "validation_target" not in item and not result.rejected
    assert not report.timed_out({"language": "wgsl", "validator": "other"}, item)
    assert not report.timed_out({"language": "hlsl", "validator": "dxc"}, item)
    assert not report.timed_out({"language": "wgsl"}, dict(item, validation_timeout=""))


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("name", sorted(wgsl_samples.PROBES))
def test_sample_draw_requires_its_own_tint_checks(monkeypatch, direction, name):
    row = Result(
        wgsl_samples.PROBES[name],
        direction,
        "supported",
        validator="naga",
        tint_checked=True,
    )
    dual = validators.Verdict(True, via_tint=True)
    naga = validators.Verdict(True)
    monkeypatch.setattr(runner, "translate", lambda *args, **kwargs: "translated")

    def draw(*steps):
        calls = iter(steps)
        monkeypatch.setattr(runner, "_validated", lambda *_: next(calls))
        result = runner._varying_draw(row)
        assert next(calls, None) is None
        return result

    for native, translated in ((naga, dual), (dual, naga), (dual, dual)):
        checked = draw(native, translated)
        assert checked.sources and checked.outcome == "supported"
        assert report._verdict(checked).get("validation_target") == (
            "tint" if native == translated == dual else None
        )
    for tool in ("naga", "tint"):
        stopped = validators.Verdict(
            False, "worker timed out", timed_out=True, via_tint=tool == "tint"
        )
        blocked = draw(stopped)
        assert not blocked.sources and not blocked.runtime
        assert report._score([blocked]) == report._score([row])
        assert (
            blocked.unrun
            == "could not verify native texture sampling draw: worker timed out"
        )
        feature = report._verdict(blocked)
        assert "validation_target" not in feature
        assert (
            report.timed_out({"language": "wgsl", "direction": direction}, feature)
            == tool
        )
    invalid = draw(validators.Verdict(False, "rejected", via_tint=True))
    assert invalid.outcome == "supported" and not invalid.validation_timeout
    assert "validation_target" not in report._verdict(invalid)
