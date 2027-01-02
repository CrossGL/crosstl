"""Observe world-space and object-space ray queries on two oblique rays through one procedural box."""

import os
from dataclasses import replace

import pytest

from tests.conformance import vulkan_hit
from tools.coverage import execution, vulkan_draws
from tools.coverage.model import PAIR, Result, Signature, Type

from .hit_queries import query_feature, query_rows


@pytest.mark.parametrize(
    "space,other_space", [("World", "Object"), ("Object", "World")]
)
@pytest.mark.parametrize("query", ("RayOrigin", "RayDirection"))
@pytest.mark.parametrize("language,other", [("hlsl", "slang"), ("slang", "hlsl")])
def test_only_the_closest_hit_float3_query_is_executable(
    space, other_space, query, language, other
):
    name = space + query
    feature = query_feature(name, language)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    pair = replace(row, direction=PAIR, into=other)
    assert execution.executable(row) and vulkan_draws.accepts(row)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    assert execution.executable(pair) and vulkan_draws.accepts(pair)
    for bad in (
        replace(feature, stage="intersection"),
        replace(feature, stage="miss"),
        replace(feature, signature=Signature(Type("float"), ())),
        replace(feature, signature=Signature(Type("float", (4,)), ())),
        replace(feature, signature=Signature(Type("int", (3,)), ())),
        replace(feature, name=other_space + query),
        replace(feature, crossgl=other_space + query),
        replace(feature, target="hlsl"),
    ):
        assert not vulkan_draws.accepts(replace(row, feature=bad))
        assert not vulkan_draws.supports(bad, paired=True, translated=True)
    for bad in (
        replace(pair, into="glsl"),
        replace(pair, into=language),
        replace(pair, reference=other),
        replace(pair, partner_target="hlsl"),
    ):
        assert not vulkan_draws.accepts(bad)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize("space,other", [("World", "Object"), ("Object", "World")])
def test_closest_hit_reads_each_ray_component(tmp_path, monkeypatch, space, other):
    origin, direction = space + "RayOrigin", space + "RayDirection"
    runtime, rows = query_rows(tmp_path, origin, direction)
    assert len(rows) == 12

    def moved(row, *, both=False):
        call = row.feature.name + "()"
        before = f"float4({call}, attributes.normal.x)"
        after = f"float4(attributes.normal.x, {call})"
        native, translated = row.sources
        assert all(source.count(before) == 1 for source in row.sources)
        if both:
            native = native.replace(before, after)
        return replace(row, sources=(native, translated.replace(before, after)))

    def changed(row, replacement):
        native, translated = row.sources
        call = row.feature.name + "()"
        return replace(row, sources=(native, translated.replace(call, replacement)))

    checks, used = execution.run(
        [
            *rows,
            moved(rows[2]),
            moved(rows[11]),
            moved(rows[0], both=True),
            changed(rows[3], other + "RayOrigin()"),
            changed(rows[8], other + "RayDirection()"),
            changed(rows[7], origin + "()"),
        ],
        runtime.id,
        workers=1,
    )
    assert used == [runtime.id] and len(checks) == 18
    for row in checks[:12]:
        assert row.runtime == runtime.id and row.outcome == "supported"
    for row in checks[12:14]:
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert "caller word 0" in row.detail
    assert not checks[14].runtime and "native probe diverged" in checks[14].unrun
    for row, builtin in zip(
        checks[15:],
        (origin + "KHR", direction + "KHR", direction + "KHR"),
    ):
        assert not row.runtime and builtin in row.unrun

    if space == "Object":
        # Both shaders and the observer can agree on the wrong coordinates.
        launch = vulkan_hit.launch

        def identity(*args, **kwargs):
            assert kwargs.pop("reflected") is True
            return launch(*args, **kwargs)

        monkeypatch.setattr(vulkan_hit, "launch", identity)
        checks, _ = execution.run([rows[0], rows[-1]], runtime.id, workers=1)
        assert len(checks) == 2
        for row in checks:
            assert not row.runtime and "native probe diverged" in row.unrun
