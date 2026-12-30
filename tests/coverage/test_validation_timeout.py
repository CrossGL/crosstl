"""Only an explicit compiler timeout can withhold attribution for a coverage gap."""

import subprocess

import pytest

from tools.coverage import __main__ as cli
from tools.coverage import pairs, report, runner, validators, wgsl_samples
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type


def _abs(language):
    word = Type("float")
    return Feature(
        language, "function", "abs", Signature(word, (Param(word),)), crossgl="abs"
    )


def test_timeout_hides_only_the_path(monkeypatch, tmp_path):
    def timeout(arguments, **options):
        assert options["timeout"] == validators.TIMEOUT
        raise subprocess.TimeoutExpired(arguments, options["timeout"])

    monkeypatch.setattr(validators, "_run_compiler", timeout)
    verdict = validators.run(
        [str(tmp_path / "private" / "nvcc"), "input.cu"], str(tmp_path)
    )
    assert verdict.timed_out and not verdict.accepted
    assert verdict.log == f"nvcc timed out after {validators.TIMEOUT} s"


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("route", ["input", "output", "pair"])
def test_typed_failures_do_not_change_the_score(monkeypatch, capsys, native, route):
    log = f"dxc timed out after {validators.TIMEOUT} s"
    monkeypatch.setattr(validators, "available", lambda *_: True)
    monkeypatch.setattr(runner, "lower", lambda *_: ("abs", ""))
    monkeypatch.setattr(runner, "_verdicts", None)
    checks = []
    typed = True

    def validate(language, source, stage, entry, target):
        checks.append((language, bool(entry)))
        if bool(entry) == native:
            return validators.Verdict(False, log, timed_out=typed)
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "validate", validate)

    def check():
        if route == "pair":
            return pairs.run_pair(_abs("glsl"), "glsl", "hlsl", _abs("hlsl"))
        run = runner.run_input if route == "input" else runner.run_output
        return run(_abs("hlsl"), "hlsl")

    result = check()
    assert checks and result.outcome == ("untested" if native else "wrong")
    assert result.validation_timeout == "dxc"
    assert log in result.detail
    assert not result.rejected and not result.runtime
    item = report._verdict(result)
    assert report.timed_out({"language": "hlsl"}, item) == "dxc"
    cli._validation_warnings([result, result])
    warning = capsys.readouterr().err
    assert "2 " in warning and "timed out during dxc validation" in warning

    # Even identical text is an ordinary rejection without a timeout from the process wrapper.
    typed = False
    rejected = check()
    assert not rejected.validation_timeout
    assert report._score([result]) == report._score([rejected])
    assert "validation_timeout" not in report._verdict(rejected)
    if route == "pair" and not native:
        assert rejected.rejected
    cli._validation_warnings([rejected])
    assert not capsys.readouterr().err


@pytest.mark.parametrize("pair", [False, True])
def test_companion_draw_compilation_preserves_the_target_timeout(monkeypatch, pair):
    feature = wgsl_samples.PROBES["textureSampleBias"]
    if pair:
        word = Type("float", (3,))
        feature = Feature(
            "glsl",
            "function",
            "dFdx",
            Signature(word, (Param(word),)),
            crossgl="dFdx",
            stage="fragment",
        )
    row = Result(
        feature,
        PAIR if pair else "output",
        "supported",
        into="wgsl" if pair else "",
        validator="naga",
    )
    log = f"naga timed out after {validators.TIMEOUT} s"
    monkeypatch.setattr(runner, "translate", lambda *args, **kwargs: "shader")

    def result(native, timeout=True):
        verdict = validators.Verdict(False, log, timed_out=timeout)
        verdicts = [verdict] if native else [validators.Verdict(True), verdict]
        monkeypatch.setattr(runner, "_validated", lambda *args: verdicts.pop(0))
        checked = runner._varying_draw(row)
        assert not verdicts and not checked.sources and not checked.runtime
        return checked

    unrun = result(True)
    assert unrun.outcome == "supported" and log in unrun.unrun
    failed = result(False)
    assert failed.outcome == "wrong" and failed.into == row.into
    assert report.timed_out({"language": "wgsl"}, report._verdict(failed)) == "naga"
    rejected = result(False, timeout=False)
    assert rejected.outcome == "wrong" and not rejected.validation_timeout
