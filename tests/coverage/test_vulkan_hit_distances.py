"""Check the incoming ray minimum and accepted procedural hit separately."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, vulkan_draws
from tools.coverage.model import PAIR, Param, Result, Signature, Type

from .hit_queries import query_feature, query_rows


@pytest.mark.parametrize("name", ("RayTMin", "RayTCurrent"))
@pytest.mark.parametrize("language,other", [("hlsl", "slang"), ("slang", "hlsl")])
def test_only_the_scalar_closest_hit_distance_is_executable(name, language, other):
    feature = query_feature(name, language)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    pair = replace(row, direction=PAIR, into=other)
    assert execution.executable(row) and vulkan_draws.accepts(row)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    assert execution.executable(pair) and vulkan_draws.accepts(pair)
    for bad in (
        replace(feature, stage="intersection"),
        replace(feature, stage="any-hit"),
        replace(feature, group=""),
        replace(feature, target="hlsl"),
        replace(feature, language="wgsl"),
        replace(feature, signature=Signature(Type("uint"), ())),
        replace(feature, signature=Signature(Type("float"), (Param(Type("float")),))),
        replace(feature, crossgl="RayTMax"),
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
def test_closest_hit_reads_both_ends_of_each_ray_interval(tmp_path):
    runtime, rows = query_rows(tmp_path, "RayTCurrent", "RayTMin")
    assert len(rows) == 12

    def moved(row, *, first=False, both=False):
        call = row.feature.name + "()"
        before = f"float4(attributes.normal, {call})"
        # Splitting the normal in HLSL introduces an extra store in DXC.
        # Keep the single-store control on both compiler paths.
        after = (
            f"float4({call}, attributes.normal)"
            if first
            else f"float4(attributes.normal.xy, {call}, attributes.normal.z)"
        )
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
            moved(rows[11], first=True),
            moved(rows[0], first=True, both=True),
            changed(rows[3], "RayTMin()"),
            changed(rows[8], "RayTCurrent()"),
            changed(rows[7], "0.125"),
        ],
        runtime.id,
        workers=1,
    )
    assert used == [runtime.id] and len(checks) == 18
    for row in checks[:12]:
        assert row.runtime == runtime.id and row.outcome == "supported"
    for row, index in zip(checks[12:14], (2, 0)):
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert f"caller word {index}" in row.detail
    assert not checks[14].runtime and "native probe diverged" in checks[14].unrun
    for row, builtin in zip(checks[15:], ("RayTmaxKHR", "RayTminKHR", "RayTminKHR")):
        assert not row.runtime and builtin in row.unrun
