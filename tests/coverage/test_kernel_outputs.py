"""A scalar kernel can compile after losing the only write to its result."""

import re

import pytest

from tests.coverage.issue_cases import (
    backend_row,
    coverage_report,
    feature_entry,
    issues_after,
)
from tools.coverage import entries, issues, runner, validators
from tools.coverage.model import Feature, Param, Signature, Type

LANGUAGES = ("cuda", "hip", "mojo")


def absolute(language):
    value = Type("float" if language == "mojo" else "int")
    return Feature(
        language, "function", "abs", Signature(value, (Param(value),)), crossgl="abs"
    )


def without_store(source):
    changed, count = re.subn(
        r"^    outp\[(?:i|Int\(i\))\] = r;?\n", "", source, flags=re.M
    )
    assert count == 1
    return changed


@pytest.mark.parametrize("language", LANGUAGES)
@pytest.mark.parametrize("direction", ["input", "output"])
def test_local_arithmetic_alone_cannot_produce_the_result(language, direction):
    native = direction == "input"
    probe = runner._row_probe(absolute(language), language if native else "crossgl")
    hub = (
        runner.translate(probe.source, probe.suffix, "cgl", language)
        if native
        else probe.source
    )
    emitted = runner.translate(hub, ".cgl", language, "cgl")

    def check(code, original=probe.source):
        return entries.missing(language, "compute", code, probe=original)

    assert not check(emitted)
    assert not check(emitted.replace("outp", "result"))
    missing = without_store(emitted)
    comment = "# outp[Int(i)] = r" if language == "mojo" else "// outp[i] = r;"
    assert entries.OUTPUT in check(missing + "\n" + comment)
    no_slot = missing.replace(", outp: UnsafePointer[Float32, MutAnyOrigin]", "")
    no_slot = no_slot.replace(", int* outp", "").replace("__device__ int* outp;", "")
    assert "outp" not in no_slot
    assert entries.OUTPUT in check(no_slot)
    assert_single_report(language, direction, check(no_slot))
    assert not check(missing, "")
    assert not check(missing, "#if 0\n" + probe.source + "\n#endif")
    assert not check(missing, probe.source.replace("outp[i] =", "// outp[i] ="))
    assert not check(missing, probe.source.replace("outp[i] =", "outp[i] =="))
    assert not check(missing.replace("outp", "alternate"))
    assert not check(missing.replace("abs(a0)", "store(a0)"))
    assert not check(missing + "\n" + emitted)


@pytest.mark.parametrize(
    "change",
    [
        "#define store(x) sink(x)\n",
        "__device__ float* sink;\n",
        "__device__ int store(int value) { return value; }\n",
    ],
)
def test_unknown_preamble_may_provide_a_side_effect(change):
    original = "outp[i] = abs(iin[i]);"
    source = "__global__ void probe(int* iin) {\nint r = abs(iin[i]);\n}"
    assert entries.OUTPUT in entries.missing("cuda", "compute", source, probe=original)
    assert not entries.missing("cuda", "compute", change + source, probe=original)


@pytest.mark.parametrize("language", LANGUAGES)
def test_a_compiler_accepted_lost_store_is_wrong(monkeypatch, language):
    import crosstl

    if not validators.available(language):
        pytest.skip(f"{validators.TOOLS[language]} is not installed")
    original = crosstl.translate

    def lose_store(*args, backend, **kwargs):
        source = original(*args, backend=backend, **kwargs)
        return (
            without_store(source)
            if backend == runner.OUTPUT_BACKENDS[language]
            else source
        )

    monkeypatch.setattr(crosstl, "translate", lose_store)
    result = runner.run_output(absolute(language), language)
    assert result.outcome == "wrong", result.detail
    assert entries.OUTPUT in result.detail
    assert not result.sources


def assert_single_report(language, direction, failure):
    def report(outcome, detail=""):
        if detail and direction == "input":
            detail = "after the round trip: " + detail
        row = backend_row(
            language, direction, [feature_entry("abs", outcome, detail=detail)]
        )
        return coverage_report(row)

    measured = report("wrong", failure)
    actions = issues.plan(measured, [])
    [bug] = [a for a in actions if a.key.startswith("wrong/")]
    assert "cannot write the output buffer" in bug.body
    state = issues_after(actions)
    empty = report("wrong", entries.OUTPUT + "\nThe compute entry is empty.")
    [prior] = [a for a in issues.plan(empty, []) if a.key.startswith("wrong/")]
    assert prior.key == bug.key
    for snapshot in (measured, report("untested")):
        assert not any(a.key == bug.key for a in issues.plan(snapshot, state))
    [close] = [a for a in issues.plan(report("supported"), state) if a.key == bug.key]
    assert (close.kind, close.reason) == ("close", "completed")
