"""Read original ES buffers before judging the unmodified OpenCL translations."""

import os
import struct
from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    gles_from_opencl,
    issues,
    linking,
    opencl_compute,
)
from tools.coverage import opencl_from_gles as host
from tools.coverage import pairs, probes, report, runner, validators
from tools.coverage.model import DirectCompute, Feature, Result


def _row():
    feature = Feature("gles", "type", "array", None)
    probe = probes.build(feature, feature.language)
    return Result(
        feature,
        "pair",
        "supported",
        into="opencl",
        direct=DirectCompute(feature, probe.source),
        sources=(probe.source, "kernel"),
    )


def test_only_the_original_bounded_es_program_can_be_a_reference(monkeypatch):
    row = _row()
    partner = replace(row.feature, language="opencl")
    checked = []
    monkeypatch.setattr(validators, "available", lambda *args: True)

    def validate(language, source, stage, *args):
        checked.append((language, source, stage))
        return validators.Verdict(True)

    monkeypatch.setattr(runner, "_validated", validate)
    actual = pairs.run_pair(row.feature, "gles", "opencl", partner)
    assert execution.executable(actual) and not actual.reference
    shader, kernel = actual.sources
    assert shader == row.sources[0]
    assert ("opencl", kernel, "compute") in checked
    assert not execution.unlowered([actual])
    for change in (
        dict(name="other"),
        dict(stage="fragment"),
        dict(category="function"),
        dict(extension="GL_EXT_unknown"),
        dict(target="vulkan"),
    ):
        assert not host.matches(row.feature, replace(partner, **change))
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **change))
        )
    for change in (
        dict(reference="opencl"),
        dict(partner_target="vulkan"),
        dict(sources=(shader.replace("iin[i]", "iin[0]"), kernel)),
        dict(sources=(shader.replace("binding = 0", "binding = 3"), kernel)),
        dict(sources=(shader.replace("local_size_x = 1", "local_size_x = 2"), kernel)),
    ):
        assert not execution.executable(replace(actual, **change))
    assert host._bounded(kernel, ["fin", "iin"])
    for bad in (
        kernel.replace("float* b0", "int* b0"),
        kernel.replace("b0[i]", "b0[i+1]"),
        kernel.replace("b0[i]", "*(&b0[i])"),
        kernel.replace("b0[i]", "b0[0]"),
        kernel.replace("b0[i]", "b5[i]"),
        kernel.replace("get_global_id(0)", "get_global_id(1)"),
        kernel.replace("reqd_work_group_size(1", "reqd_work_group_size(2"),
        kernel.replace("__kernel", "#define b0 b2\n__kernel"),
        kernel.replace("float values", "i = 0; float values"),
        kernel.replace("float values", "__global float *alias = b0; float values"),
    ):
        assert kernel != bad and not host._bounded(bad, ["fin", "iin"])


def test_reverse_selection_requires_both_devices_and_the_exact_native_words(
    monkeypatch,
):
    row = _row()
    samples = [((k * 5 % 16) * 0.5 - 3.75) * (k & 3) for k in range(16)] * 4
    words = list(struct.unpack("64I", struct.pack("64f", *samples)))
    assert words[0] == 0x80000000
    native = {"version": "ES", "words": words}
    other = {"version": "OpenCL", "words": words}
    calls = []

    def reference(api, jobs, root):
        assert api == "opengles" and jobs[0]["opencl_pair"] == row.sources[0]
        assert jobs[0]["native"] and jobs[0]["inputs"] == ["fin", "iin"]
        calls.append("reference")
        return {0: native}, host.DEVICES[0]

    def translated(batch):
        root, jobs = batch
        assert jobs == [
            (0, "array", "", {"translation": "kernel", "inputs": ["fin", "iin"]})
        ]
        calls.append("translation")
        return {0: other}

    monkeypatch.setattr(linking, "_link_chunk", reference)
    monkeypatch.setattr(opencl_compute, "_batch", translated)
    for selector in (*host.DEVICES, gles_from_opencl.RUNTIME, "vulkan-lavapipe"):
        (missing,), used = execution.run([replace(row, runtime=host.RUNTIME)], selector)
        assert not calls and not used and not missing.runtime
        assert missing.unrun == host.NOT_SELECTED and not execution.idle([missing])
    for selector in (host.RUNTIME, ",".join(host.DEVICES), "available"):
        (ok,), used = execution.run([row], selector)
        assert ok.runtime == host.RUNTIME and set(used) == set(host.DEVICES)
        assert not execution.idle([ok])
        assert calls == ["reference", "translation"]
        calls.clear()
    changed = [0, *words[1:]]
    other["words"] = changed
    (bad,), _ = execution.run([row], host.RUNTIME)
    assert (
        bad.outcome == "wrong" and "expected 0x80000000, got 0x00000000" in bad.detail
    )
    assert issues.device_check(bad.detail) == ("runtime", host.RUNTIME)
    # An equal but sign-changing device pair does not pass the independent check.
    native["words"] = changed
    calls.clear()
    (miss,), used = execution.run([row], host.RUNTIME)
    assert calls == ["reference"] and not used and not miss.runtime
    assert "its native probe diverged" in miss.unrun
    assert "expected 0x80000000, got 0x00000000" in miss.unrun
    assert execution.idle([miss]) == ["gles to opencl"]
    (cell,) = report._pairs([ok, miss], [], execute=True)
    assert cell["executes"] and cell["executions"] == {host.RUNTIME: 1}
    for record in (native, other):
        for invalid in ([], words[:-1], words + [0], [True] * 64):
            record["words"] = invalid
            (unknown,), used = execution.run([row], host.RUNTIME)
            assert unknown.unrun and not unknown.runtime and not used
        record["words"] = words
        version = record.pop("version")
        (unknown,), used = execution.run([row], host.RUNTIME)
        assert unknown.unrun and not unknown.runtime and not used
        record["version"] = version

    native["wrong"] = execution._BROKEN["memory-corruption"]
    (corrupt,), used = execution.run([row], host.RUNTIME)
    assert not used and not corrupt.runtime and "native probe changed" in corrupt.unrun
    del native["wrong"]
    for failure in execution.RUNTIME_FAILURES:
        other.clear()
        other["failure"] = failure
        (unknown,), used = execution.run([row], host.RUNTIME)
        assert not used and not unknown.runtime
        assert unknown.runtime_failures == {host.RUNTIME: failure}

    calls.clear()
    monkeypatch.setattr(
        linking, "_link_chunk", lambda *args: ({0: native}, "opengl-llvmpipe")
    )
    (unavailable,), used = execution.run([row], host.RUNTIME)
    assert not calls and not used and not unavailable.runtime
    assert "no native ES readback" in unavailable.unrun


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_native_es_and_opencl_check_helpers_and_untouched_lanes():
    rows = []
    for category, name, before, after in (
        ("control-flow", "function-call", "x * 2.0f", "x * 3.0f"),
        ("control-flow", "inout-argument-lvalues", " + 1.0f", " + 2.0f"),
        ("type", "constant-array-size", "* 8192.0f", "* 4096.0f"),
        (
            "control-flow",
            "short-circuit-logic",
            "b2[i] = 2.0f;",
            "b2[i] = 2.0f; } else { b2[i] = 0.0f;",
        ),
    ):
        feature = Feature("gles", category, name, None)
        row = pairs.run_pair(
            feature, "gles", "opencl", replace(feature, language="opencl")
        )
        assert execution.executable(row), row
        source, kernel = row.sources
        assert before in kernel
        rows.extend(
            (row, replace(row, sources=(source, kernel.replace(before, after))))
        )
    for statement in ("b0[i] = 31.0f;", "b2[i] = b0[i + 1];"):
        altered = kernel.rstrip()[:-1] + statement + "\n}\n"
        rows.append(replace(row, sources=(source, altered)))
    checked, used = execution.run(rows, host.RUNTIME)
    assert set(used) == set(host.DEVICES)
    for accurate, altered in zip(checked[:8:2], checked[1:8:2]):
        assert (
            accurate.runtime == host.RUNTIME and accurate.outcome == "supported"
        ), accurate
        assert altered.runtime == host.RUNTIME and altered.outcome == "wrong", altered
        assert execution.DIVERGED in altered.detail, altered
    corruption, unsafe = checked[-2:]
    assert (
        corruption.outcome == "wrong"
        and execution._BROKEN["memory-corruption"] in corruption.detail
    )
    assert not unsafe.runtime and "storage indexing" in unsafe.unrun
