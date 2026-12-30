"""Compute probes that run although their CrossGL probe calls a counterpart overload or their construct reads nothing."""

from dataclasses import replace

import pytest

from tools.coverage import (
    crossgl,
    execution,
    features,
    probes,
    runner,
    templates,
    validators,
)
from tools.coverage.model import Feature, Param, Signature, Type
from tools.coverage.upstream import UpstreamError

from .execution_cases import metal_runs

INT = Type("int")
ADD = Signature(INT, (Param(INT, "inout"), Param(INT, "in")))
# The pinned features these tests use, written out so that the tests need no feature sources; the last test checks
# them against the pinned lists where those are cached.
FEATURES = {
    ("metal", "atomic_fetch_add_explicit"): Feature(
        "metal",
        "function",
        "atomic_fetch_add_explicit",
        Signature(INT, (*ADD.params, Param(Type("", opaque="memory_order"), "const"))),
        group="atomic",
        crossgl="atomicAdd",
        stage="compute",
        counterpart=ADD,
    ),
    ("wgsl", "textureNumLevels"): Feature(
        "wgsl",
        "function",
        "textureNumLevels",
        Signature(Type("uint"), (Param(Type("", opaque="texture_2d<T>"), "in"),)),
        group="textures",
        crossgl="textureQueryLevels",
        stage="compute",
        counterpart=Signature(INT, (Param(Type("", opaque="sampler2D"), "in"),)),
    ),
    **{
        (language, name): Feature(
            language, "compute", name, None, group=f"BuiltIn.{group}", stage="compute"
        )
        for language, name, group in (
            ("metal", "local-invocation-id", "LocalInvocationId"),
            ("metal", "subgroup-size", "SubgroupSize"),
            ("metal", "workgroup-size", "WorkgroupSize"),
            ("cuda", "local-invocation-id", "LocalInvocationId"),
        )
    },
}


def _metal(name: str) -> Feature:
    return FEATURES["metal", name]


def _supported_everywhere(monkeypatch):
    monkeypatch.setattr(validators, "available", lambda language, target="": True)
    monkeypatch.setattr(
        runner, "_output_verdict", lambda feature, language: (feature, None, None)
    )

    def translated(source, suffix, backend, source_backend):
        if backend == "wgsl":
            return probes.build(FEATURES["wgsl", "textureNumLevels"], "wgsl").source
        return "translated metal"

    monkeypatch.setattr(runner, "translate", translated)
    monkeypatch.setattr(
        runner, "_validated", lambda *args, **kwargs: validators.Verdict(True)
    )


def test_a_counterpart_probe_records_the_elements_its_call_reads():
    feature = _metal("atomic_fetch_add_explicit")
    assert feature.counterpart is not None
    native = probes.build(feature, "metal")
    crossgl = probes.build(feature, "crossgl")
    # The memory order is a constant, so both calls read one int and update the output buffer atomically.
    assert native.reads == crossgl.reads
    assert native.reads[0] == "int" and native.reads[-1].startswith("-> atomic ")


def test_a_counterpart_probe_that_stores_another_result_reads_differently():
    # textureNumLevels stores a u32, where CrossGL's textureQueryLevels stores an int.
    feature = FEATURES["wgsl", "textureNumLevels"]
    assert probes.build(feature, "wgsl").reads != probes.build(feature, "crossgl").reads


def test_the_output_row_runs_a_counterpart_probe_only_when_it_reads_alike(
    monkeypatch,
):
    _supported_everywhere(monkeypatch)
    added = runner.run_output(_metal("atomic_fetch_add_explicit"), "metal")
    assert added.outcome == "supported"
    assert added.sources == (
        probes.build(_metal("atomic_fetch_add_explicit"), "metal").source,
        "translated metal",
    )
    feature = FEATURES["wgsl", "textureNumLevels"]
    levels = runner.run_output(feature, "wgsl")
    assert levels.outcome == "supported" and "array<i32>" in levels.sources[0]
    # A changed overload must still pass the ordinary storage comparison.
    different = replace(feature.counterpart, result=Type("int", (2,)))
    skipped = runner.run_output(replace(feature, counterpart=different), "wgsl")
    assert skipped.outcome == "supported" and skipped.sources == ()


@pytest.mark.parametrize(("language", "inputs"), [("metal", ("fin",)), ("cuda", ())])
def test_a_construct_that_reads_nothing_declares_an_input_only_for_execution(
    monkeypatch, language, inputs
):
    # The real compute built-ins read fin[i]. Use a constant store to exercise
    # the fallback for constructs that don't read a buffer.
    feature = FEATURES[language, "local-invocation-id"]
    constant = templates.Template("outp[i] = 1.0;")
    monkeypatch.setitem(templates.TEMPLATES[language], feature.name, constant)
    monkeypatch.setitem(crossgl.CONSTRUCTS, feature.name, constant)
    assert execution.runs(language) == bool(inputs)
    for dialect in (language, "crossgl"):
        source = probes.build(feature, dialect).source
        assert "outp[i] = 1.0;" in source
        assert execution.input_buffers(source) == inputs, dialect


@pytest.mark.skipif(
    not metal_runs() or not validators.available("metal"), reason="no Metal runtime"
)
def test_metal_runs_counterpart_and_construct_probes_with_a_verdict():
    results = [
        runner.run_output(_metal(name), "metal")
        for name in ("atomic_fetch_add_explicit", "local-invocation-id")
    ]
    assert all(execution.executable(result) for result in results)
    ran, used = execution.run(results, "metal-apple")
    assert used == ["metal-apple"]
    assert [(r.outcome, r.runtime, r.unrun) for r in ran] == [
        ("supported", "metal-apple", "")
    ] * 2


@pytest.mark.parametrize("language", sorted({language for language, _ in FEATURES}))
def test_the_features_match_the_pinned_lists(language):
    try:
        pinned = {f.name: f for f in features.load(language, offline=True)}
    except UpstreamError:
        pytest.skip(f"the {language} feature sources are not cached")
    for (owner, name), feature in FEATURES.items():
        if owner == language:
            assert pinned[name] == feature, name
