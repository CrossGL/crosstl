"""Build the storage and payload variants for one or more hit queries."""

import pytest

from tests.conformance import runtimes
from tools.coverage import lowering, probes, runner, validators, vulkan_draws
from tools.coverage.model import PAIR, Feature, Signature, Type


def query_feature(name, language):
    if name in (
        "WorldRayOrigin",
        "WorldRayDirection",
        "ObjectRayOrigin",
        "ObjectRayDirection",
    ):
        result = Type("float", (3,))
    else:
        result = Type("uint" if name == "HitKind" else "float")
    return Feature(
        language,
        "function",
        name,
        Signature(result, ()),
        group="intrinsics" if language == "hlsl" else "hlsl",
        crossgl=name,
        stage="closest-hit",
    )


def query_rows(tmp_path, *names):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not all(lowering.can_lower(lang) for lang in ("hlsl", "slang", "glsl")):
        pytest.skip("requires DXC, slangc and glslang")
    if not validators.available("spirv"):
        pytest.skip("requires SPIR-V tools")

    jobs = []
    for name in names:
        for language, other in (("hlsl", "slang"), ("slang", "hlsl")):
            f = query_feature(name, language)
            jobs.extend((f, side, language) for side in ("input", "output"))
            jobs.append((f, PAIR, other, query_feature(name, other)))
    rows = runner.run(jobs, workers=1, keep=tmp_path)
    assert len(rows) == len(jobs) == 6 * len(names)
    for row, job in zip(rows, jobs):
        assert row.feature == job[0] and row.direction == job[1]
        assert row.into == (job[2] if job[1] == PAIR else "")
        assert row.outcome == "supported" and vulkan_draws.accepts(row)
        language = row.feature.language
        leg = "to-" + row.into if row.direction == PAIR else row.direction
        folder = tmp_path / (language + "-" + leg) / row.feature.name
        original = probes.build(row.feature, "crossgl" if leg == "output" else language)
        assert "outp" in original.source
        assert (folder / ("probe" + original.suffix)).read_text() == original.source
        native, translated = row.sources
        assert "StructuredBuffer" not in native + translated
        call = row.feature.name + "()"
        assert call in native and call in translated
        assert (folder / ("draw-native." + language)).read_text() == native
        assert (
            folder / ("draw-translated." + (row.into or language))
        ).read_text() == translated
    return runtime, rows
