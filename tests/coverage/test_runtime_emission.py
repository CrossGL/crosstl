"""Report missing runtime modules independently of execution verdicts."""

from dataclasses import replace

import pytest

from tools.coverage import execution, lowering, probes, report
from tools.coverage.model import Result
from tools.tracker import engine
from tools.tracker.model import Issue
from tools.tracker.sources import probes as checks

from .execution_cases import SIN, fake_harness

DEVICE = "vulkan-lavapipe"
NATIVE_ERROR = "error[E0277]: no implementation for this expression\n   --> probe.rs:14:40\n 14 | source text"
GENERATED_ERROR = "error[E0308]: mismatched types\n   --> /private/path/probe.rs:20:5"


@pytest.mark.parametrize(
    ("native", "translated", "missing"),
    [
        (NATIVE_ERROR, None, "native (E0277, line 14, column 40)"),
        ("warning\n" * 12 + NATIVE_ERROR, None, "native (E0277, line 14, column 40)"),
        (None, GENERATED_ERROR, "translated (E0308)"),
        (None, "error[E30015]: unknown\n --> probe.slang:7:9", "translated (E30015)"),
        (
            NATIVE_ERROR,
            GENERATED_ERROR,
            "native (E0277, line 14, column 40) and translated (E0308)",
        ),
        ("", None, "native"),
        (None, "error[E999999999]: unexpected\n--> probe.rs:14:40", "translated"),
        (
            None,
            "error[E0308]: bad\n--> probe.rs:20:5 trailing text",
            "translated (E0308)",
        ),
        (
            "driver failed in /private/path",
            "unrecognized diagnostic",
            "native and translated",
        ),
    ],
)
def test_each_missing_module_names_its_shader_without_echoing_compiler_output(
    monkeypatch, native, translated, missing
):
    feature = replace(SIN, language="rust")
    source = probes.build(feature, "rust").source
    probe = Result(feature, "input", "supported", sources=(source, source + "\n"))
    fake_harness(monkeypatch, "preserved", 0, DEVICE)
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)

    def lower(language, text, *args, **kwargs):
        error = native if text == source else translated
        return ("", error) if error is not None else ("; SPIR-V", "")

    monkeypatch.setattr(lowering, "lower", lower)
    [result], used = execution.run([probe], DEVICE, workers=1)
    assert used == [DEVICE]
    assert not result.runtime and not result.runtime_failures
    assert result.outcome == "supported" and not result.detail
    assert result.unrun == (
        f"on {DEVICE}, rust-gpu writes no SPIR-V for it\nMissing SPIR-V: {missing}"
    )

    def scan(row):
        data = report.build([row], ["rust"], ["input"], True)
        return checks.rows(data, "o/r")

    failed = scan(result)
    (finding,) = failed.findings
    assert finding.key == "probe/rust/runtime/vulkan-lavapipe"
    assert result.unrun in finding.body
    issue = Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)
    previous = scan(replace(result, unrun=result.unrun.splitlines()[0])).findings[0]
    (edit,), waiting = engine.plan([failed], [replace(issue, body=previous.body)])
    assert not waiting and edit.kind == "edit" and edit.key == finding.key
    for check in (failed, scan(probe), scan(replace(probe, runtime="other-device"))):
        assert engine.plan([check], [issue]) == ([], 0)
    recovered = scan(replace(probe, runtime=DEVICE))
    (close,), waiting = engine.plan([recovered], [issue])
    assert not waiting and close.kind == "close" and close.key == finding.key
