"""Prove both device results independently for OpenCL C to GLSL ES matrix cells."""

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
    pairs,
    probes,
    report,
    runner,
    validators,
)
from tools.coverage.model import DirectCompute, Feature, Result


def _row(name="integer-arithmetic", category="operator"):
    feature = Feature("opencl", category, name, None)
    probe = probes.build(feature, feature.language)
    return Result(
        feature,
        "pair",
        "supported",
        into="gles",
        direct=DirectCompute(feature, probe.source),
        sources=(probe.source, "shader"),
    )


def _words(samples):
    return [struct.unpack("I", struct.pack("f", x))[0] for x in samples]


def test_only_matching_raw_scalar_constructs_attach_both_compiled_sources(monkeypatch):
    row = _row()
    partner = replace(row.feature, language=row.into)
    checked = []
    monkeypatch.setattr(validators, "available", lambda *args: True)

    def validate(language, source, stage, *args):
        checked.append((language, source, stage))
        return validators.Verdict(True)

    monkeypatch.setattr(runner, "_validated", validate)
    actual = pairs.run_pair(row.feature, "opencl", "gles", partner)
    assert execution.executable(actual)
    assert actual.sources[0] == row.sources[0]
    assert not actual.reference and not linking.linkable(actual)
    assert ("gles", actual.sources[1], "compute") in checked
    assert not execution.unlowered([actual])
    for change in (
        dict(name="other"),
        dict(stage="fragment"),
        dict(category="function"),
        dict(extension="GL_EXT_unknown"),
        dict(target="vulkan"),
    ):
        assert not gles_from_opencl.matches(row.feature, replace(partner, **change))
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **change))
        )
    for change in (
        dict(reference="gles"),
        dict(partner_target="vulkan"),
        dict(direction="input"),
        dict(outcome="refused"),
        dict(sources=(row.sources[0].replace("iin[i]", "iin[i + 1u]"), "shader")),
    ):
        assert not execution.executable(replace(row, **change))
    assert not execution.executable(_row("swizzle", "type"))


def test_both_devices_and_complete_independent_words_are_required(monkeypatch):
    row = _row("array", "type")
    words = _words([(((k * 5) % 16) * 0.5 - 3.75) * (k & 3) for k in range(16)] * 4)
    assert words[0] == 0x80000000
    native = {"version": "PoCL", "words": words}
    other = {"version": "Mesa", "words": words}
    calls = []

    def read(batch):
        root, jobs = batch
        assert jobs == [(0, "array", "", {"reference": row.sources[0]})]
        calls.append("native")
        return {0: native}

    def translated(api, jobs, root):
        assert api == "opengles"
        assert jobs[0]["inputs"] == ("fin", "iin")
        calls.append(jobs[0]["opencl_pair"])
        return {0: other}, "opengles-llvmpipe"

    monkeypatch.setattr(opencl_compute, "_batch", read)
    monkeypatch.setattr(linking, "_link_chunk", translated)
    runtime = gles_from_opencl.RUNTIME
    for selector in (*gles_from_opencl.DEVICES, "vulkan-lavapipe"):
        (missing,), used = execution.run([replace(row, runtime=runtime)], selector)
        assert not used and not calls and not missing.runtime
        assert missing.unrun == gles_from_opencl.NOT_SELECTED
        assert not execution.idle([missing], runtimes=selector)
    for selector in (runtime, ",".join(gles_from_opencl.DEVICES), "available"):
        (ok,), used = execution.run([row], selector)
        assert ok.runtime == runtime and ok.outcome == "supported"
        assert set(used) == set(gles_from_opencl.DEVICES) and not execution.idle([ok])
    other["words"] = [0, *words[1:]]
    (wrong,), _ = execution.run(
        [replace(row, sources=(row.sources[0], "changed"))], runtime
    )
    assert calls == ["native", "shader"] * 3 + ["native", "changed"]
    assert wrong.outcome == "wrong" and "0x80000000, got 0x00000000" in wrong.detail
    assert issues.device_check(wrong.detail) == ("runtime", runtime)
    (cell,) = report._pairs([wrong], [], execute=True)
    assert cell["executes"] and cell["executions"] == {runtime: 1}
    # Even identical device answers earn no credit if the original is incorrect.
    native.update(other)
    for record in (native, other):
        for bad in (
            other["words"] if record is native else [],
            words[:-1],
            words + [0],
            [True] * 64,
        ):
            record["words"] = bad
            (unknown,), used = execution.run([row], runtime)
            assert not unknown.runtime and not used and unknown.unrun
            assert execution.idle([unknown]) == ["opencl to gles"]
        record["words"] = words
        version = record.pop("version")
        (unknown,), used = execution.run([row], runtime)
        assert not unknown.runtime and not used and unknown.unrun
        record["version"] = version


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_native_and_es_controls_verify_every_word_and_untouched_storage():
    def case(row):
        return pairs.run_pair(
            row.feature, "opencl", "gles", replace(row.feature, language="gles")
        )

    original = case(_row())
    conditional = case(_row("short-circuit-logic", "control-flow"))
    empty = case(_row("for-loop", "control-flow"))
    assert all(execution.executable(r) for r in (original, conditional, empty))
    native, shader = original.sources

    def change(before, after, row=original):
        assert before in row.sources[1]
        return replace(
            row, sources=(row.sources[0], row.sources[1].replace(before, after, 1))
        )

    first = shader.index("layout(std430")
    second = shader.index("layout(std430", first + 1)
    end = shader.index("\n", second) + 1
    reordered = (
        shader[:first] + shader[second:end] + shader[first:second] + shader[end:]
    )
    cases = [
        original,
        conditional,
        empty,
        change("outp[i] =", "outp[i] = float(gl_GlobalInvocationID.x == 63u) +"),
        change("outp[i] =", "if (gl_GlobalInvocationID.x != 0u) outp[i] ="),
        change("outp[i] =", "iin[i] += 1; outp[i] ="),
        change("binding = 0", "binding = 3"),
        change("outp[i] = 1.0", "outp[i] = 3.0", conditional),
        change("outp[i] =", "outp[i+1u] ="),
        replace(
            original, sources=(native.replace("outp[i] =", "outp[i] = 1.0f +"), shader)
        ),
        replace(original, sources=(native, reordered)),
        change("local_size_x = 1", "local_size_x = 2"),
        change("binding = 0", "binding = 1"),
        replace(
            original,
            sources=(native.replace("outp[i] =", "iin[i] += 1; outp[i] ="), shader),
        ),
    ]
    results, used = execution.run(cases, gles_from_opencl.RUNTIME)
    assert set(used) == set(gles_from_opencl.DEVICES)
    for good in results[:3]:
        assert (
            good.outcome == "supported" and good.runtime == gles_from_opencl.RUNTIME
        ), good
    for wrong in results[3:8]:
        assert wrong.outcome == "wrong", wrong
        assert issues.device_check(wrong.detail) == (
            "runtime",
            gles_from_opencl.RUNTIME,
        )
    assert "Word 63" in results[3].detail
    assert "Word 0" in results[4].detail
    assert "input buffer" in results[5].detail
    assert execution.REBOUND in results[6].detail
    assert "indexing" in results[8].unrun
    assert "its native probe diverged" in results[9].unrun
    assert (
        results[10].outcome == "supported"
        and results[10].runtime == gles_from_opencl.RUNTIME
    )
    assert "workgroup" in results[11].unrun
    assert results[12].outcome == "wrong" and execution.REBOUND in results[12].detail
    assert "its native probe changed" in results[13].unrun
    assert not any(results[i].runtime for i in (8, 9, 11, 13))
