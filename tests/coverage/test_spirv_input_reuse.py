"""One generated GLSL module can supply several independent SPIR-V input checks."""

from dataclasses import replace

import pytest

from tools.coverage import lowering, probes, runner, spirv_input, validators
from tools.coverage.dialect import ProbeError
from tools.coverage.model import PAIR

from .test_spirv_input import FABS, needs_glslang


def test_only_the_exact_successful_glsl_request_can_be_reused(monkeypatch):
    current = probes.Probe("glsl", "first", "main", ".comp")
    calls = []

    def compile_source(language, source, entry, stage, **options):
        calls.append((language, source, entry, stage, options))
        if len(calls) == 1:
            return "", "compiler failed"
        return f"assembly {len(calls)}", ""

    monkeypatch.setattr(probes, "build", lambda *args, **kwargs: current)
    monkeypatch.setattr(lowering, "lower", compile_source)

    def run(language="glsl", *, feature=FABS, uniforms=False):
        return spirv_input._lowered(feature, language, uniforms=uniforms)

    with spirv_input.reuse_glsl():
        with pytest.raises(ProbeError, match="compiler failed"):
            run()
        assert run() == ("assembly 2", current)
        current = replace(current, reads=("float", "float"))
        assert run() == ("assembly 2", current)
        assert run(uniforms=True)[0] == "assembly 3"
        assert run(feature=replace(FABS, stage="fragment"))[0] == "assembly 4"
        current = replace(current, entry="different")
        assert run()[0] == "assembly 5"
        current = replace(current, source="second")
        assert run()[0] == "assembly 6"
        for language in ("slang", "hlsl"):
            assert run(language)[0] != run(language)[0]
    assert len(calls) == 10
    assert run()[0] != run()[0]


def test_a_reused_assembly_still_has_to_call_the_requested_instruction(monkeypatch):
    calls = []

    def lower(language, source, *args, **kwargs):
        calls.append(source)
        return "%r = OpExtInst %v %glsl FAbs %x", ""

    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(lowering, "lower", lower)
    with spirv_input.reuse_glsl():
        assert "FAbs" in spirv_input.build(FABS).source
        with pytest.raises(ProbeError, match="FAbs, not Sqrt"):
            spirv_input.build(replace(FABS, name="Sqrt"))
    assert len(calls) == 1


def test_serial_scope_closes_on_failure_and_between_runs(monkeypatch):
    calls = []

    def lower(*args, **kwargs):
        calls.append(args)
        return str(len(calls)), ""

    def job(item):
        assembly, _ = spirv_input._lowered(FABS, "glsl")
        if item[1] == "fail":
            raise RuntimeError("stop")
        return assembly

    monkeypatch.setattr(lowering, "lower", lower)
    monkeypatch.setattr(runner, "_job", job)
    jobs = [(FABS, "input", "spirv"), (FABS, "output", "spirv")]
    assert runner.run(jobs, workers=1) == ["1", "1"]
    with pytest.raises(RuntimeError, match="stop"):
        runner.run([*jobs, (FABS, "fail", "spirv")], workers=1)
    assert runner.run(jobs, workers=1) == ["3", "3"]
    assert job(jobs[0]) == "4"


def test_siblings_stay_together_even_across_unrelated_jobs():
    other = replace(FABS, language="glsl", name="abs")
    jobs = [
        (FABS, PAIR, "glsl", other),
        *((other, "input", "glsl") for _ in range(11)),
        (FABS, "output", "spirv"),
        (FABS, "input", "spirv"),
    ]
    batches = list(runner._batches(jobs))
    assert [i for i, _ in batches[0]] == [0, 12, 13]
    assert [len(batch) for batch in batches[1:]] == [3, 4, 4]
    assert sorted(i for batch in batches for i, _ in batch) == list(range(len(jobs)))


@needs_glslang
def test_parallel_targets_keep_their_own_validated_translations_in_job_order(tmp_path):
    if not validators.available("gles"):
        pytest.skip("requires glslang for ES")
    jobs = [
        (FABS, PAIR, target, replace(FABS, language=target, name="abs"))
        for target in ("glsl", "gles")
    ]
    jobs.insert(1, (replace(FABS, name="Sqrt", crossgl="sqrt"), "input", "spirv"))
    serial = runner.run(jobs, workers=1)
    parallel = runner.run(jobs, workers=2, keep=tmp_path)
    assert parallel == serial
    assert len(parallel) == 3 and all(row.outcome == "supported" for row in parallel)
    assert [r.into for r in parallel] == ["glsl", "", "gles"]
    for i, target in ((0, "glsl"), (2, "gles")):
        folder = tmp_path / f"spirv-to-{target}" / "FAbs"
        assert (folder / "probe.spvasm").read_text() == spirv_input.build(FABS).source
        suffix = validators.suffix(target, "compute")
        assert (folder / ("translated" + suffix)).read_text() == serial[i].sources[1]
