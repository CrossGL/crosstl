"""Exercise GLSL's argument-free collectives with live input and output bindings."""

from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    lanes,
    lowering,
    pairs,
    probes,
    semantic,
    validators,
)
from tools.coverage.model import VOID, Feature, Param, Signature, Type

BARRIER = Feature("glsl", "function", "barrier", Signature(VOID, ()), crossgl="barrier")
ELECT = Feature(
    "glsl",
    "function",
    "subgroupElect",
    Signature(Type("bool"), ()),
    crossgl="subgroupElect",
    extension="GL_KHR_shader_subgroup_basic",
)


@pytest.mark.parametrize("language", ["glsl", "gles", "crossgl"])
@pytest.mark.parametrize("feature", [BARRIER, ELECT])
def test_live_inputs_and_the_same_baseline_interface(language, feature):
    if language == "gles":
        feature = replace(feature, language=language)
    assert lanes.cooperative(feature)
    assert lanes.divergent(feature) == (feature.name == ELECT.name)
    live = probes.build(feature, language)
    base = probes.build(feature, language, baseline=True)
    scalar = "uint" if feature.name == BARRIER.name else "int"
    assert live.reads == base.reads == (scalar, f"-> {Type(scalar)!r}")
    for probe in (live, base):
        assert f"local_size_x = {execution.THREADS}" in probe.source
        assert f"{scalar[0]}in[i + 0u]" in probe.source
        assert probe.source.count("outp[i]") == 1
    assert f"{feature.name}()" not in base.source
    if feature.name == BARRIER.name:
        publish, read = live.source.split("barrier();")
        assert f"if (i == {execution.THREADS // 2}u)" in publish
        assert "tile = value ^ 1u;" in publish
        assert "outp[i] = tile ^ value;" in read
        assert "tile ^ value" not in base.source
        assert "i %" not in live.source
    else:
        active, result = live.source.split("bool elected = subgroupElect();")
        assert f"i % {lanes.SKIPPED}u != 0u" in active
        assert "value + (elected ? 1 : 0)" in result


def test_only_exact_collective_signatures_exchange_these_words():
    for other in (
        replace(BARRIER, name="memoryBarrierShared"),
        replace(BARRIER, language="hlsl"),
        replace(BARRIER, stage="fragment"),
        replace(BARRIER, signature=Signature(VOID, (Param(Type("uint")),))),
        replace(BARRIER, spelling="other"),
        replace(ELECT, signature=Signature(Type("uint"), ())),
        replace(ELECT, crossgl="other"),
        replace(ELECT, counterpart=ELECT.signature),
        replace(ELECT, category="method"),
        replace(ELECT, target="vulkan"),
    ):
        assert not lanes.glsl_collective(other)


@pytest.mark.skipif(
    not lowering.can_lower("glsl"), reason="glslang or spirv-dis is missing"
)
@pytest.mark.parametrize(
    ("feature", "operation"),
    [
        (BARRIER, "OpControlBarrier(2,2,264)"),
        (ELECT, "OpGroupNonUniformElect"),
    ],
)
def test_only_the_collective_sets_the_semantic_identity(feature, operation):
    assert semantic.lower(feature) == (operation, "")


@pytest.mark.parametrize("language", ["glsl", "gles"])
@pytest.mark.parametrize(
    ("feature", "partner", "correct", "changed"),
    [
        (
            BARRIER,
            "GroupMemoryBarrierWithGroupSync",
            f"i == {execution.THREADS // 2}u",
            "i == 1u",
        ),
        (ELECT, "WaveIsFirstLane", "WaveIsFirstLane()", "!WaveIsFirstLane()"),
    ],
)
def test_slang_preserves_both_bindings_and_detects_a_wrong_lane(
    language, feature, partner, correct, changed
):
    if not all(
        validators.available(lang) and lowering.can_lower(lang)
        for lang in ("glsl", "slang")
    ):
        pytest.skip("requires glslang, slangc and SPIR-V tools")
    from tests.conformance import runtimes

    runtime = "vulkan-lavapipe"
    if not runtimes.provision(runtimes.RUNTIMES[runtime]).available:
        pytest.skip("requires lavapipe")
    other = Feature(
        "slang",
        "function",
        partner,
        feature.signature,
        group="hlsl",
        crossgl="barrier" if feature == BARRIER else partner,
    )
    result = pairs.run_pair(
        replace(feature, language=language), language, "slang", other
    )
    assert result.outcome == "supported", result.detail
    native, translated = result.sources
    assert translated.count(correct) == 1
    faulty = replace(result, sources=(native, translated.replace(correct, changed)))
    (good, bad), _ = execution.run([result, faulty], runtime, workers=1)
    assert good.runtime == bad.runtime == runtime, (good.unrun, bad.unrun)
    assert good.outcome == "supported", good.detail
    assert bad.outcome == "wrong" and execution.DIVERGED in bad.detail
