"""Read every dispatch axis from the closest-hit shader on two different grids."""

import os
from dataclasses import replace

import pytest

from tests.conformance import vulkan_hit
from tools.coverage import execution, vulkan_draws
from tools.coverage.model import PAIR, Result, Signature, Type

from .hit_queries import query_feature, query_rows


@pytest.mark.parametrize("language,other", [("hlsl", "slang"), ("slang", "hlsl")])
@pytest.mark.parametrize("name", ("DispatchRaysIndex", "DispatchRaysDimensions"))
def test_only_unsigned_closest_hit_coordinates_are_measured(language, other, name):
    feature = query_feature(name, language)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    pair = replace(row, direction=PAIR, into=other)
    assert execution.executable(row) and execution.executable(pair)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    for bad in (
        replace(feature, stage="ray-generation"),
        replace(feature, stage="miss"),
        replace(feature, signature=Signature(Type("uint", (2,)), ())),
        replace(feature, signature=Signature(Type("int", (3,)), ())),
        replace(feature, signature=Signature(Type("float", (3,)), ())),
        replace(feature, crossgl="gl_LaunchIDEXT"),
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
def test_dispatch_axes_and_extents_must_survive_both_launches(tmp_path, monkeypatch):
    index, size = "DispatchRaysIndex", "DispatchRaysDimensions"
    runtime, rows = query_rows(tmp_path, index, size)
    assert len(rows) == 12

    def moved(row, *, both=False):
        def shift(source):
            assert source.count("float4(asfloat(") == 1
            assert source.count(", attributes.normal.x);") == 1
            return source.replace(
                "float4(asfloat(", "float4(attributes.normal.x, asfloat("
            ).replace(", attributes.normal.x);", ");")

        native, translated = row.sources
        return replace(
            row, sources=(shift(native) if both else native, shift(translated))
        )

    def swapped(row, other):
        native, translated = row.sources
        return replace(
            row,
            sources=(native, translated.replace(row.feature.name + "()", other + "()")),
        )

    checks, used = execution.run(
        [
            *rows,
            moved(rows[2]),
            moved(rows[11]),
            moved(rows[0], both=True),
            swapped(rows[3], size),
            swapped(rows[8], index),
        ],
        runtime.id,
        workers=1,
    )
    assert used == [runtime.id] and len(checks) == 17
    for row in checks[:12]:
        assert row.runtime == runtime.id and row.outcome == "supported"
    for row in checks[12:14]:
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert "caller word 0" in row.detail
    assert not checks[14].runtime and "native probe diverged" in checks[14].unrun
    for row, builtin in zip(checks[15:], ("LaunchIdKHR", "LaunchSizeKHR")):
        assert not row.runtime and builtin in row.unrun

    # The wrong coordinate still reports the correct grid size. The hit record must catch it.
    first, second = vulkan_hit.GRID_CALLERS
    altered = first.replace("uvec3(2, 5, 1)", "uvec3(3, 2, 1)")
    assert altered != first
    monkeypatch.setattr(vulkan_hit, "GRID_CALLERS", (altered, second))
    checks, _ = execution.run([rows[-1]], runtime.id, workers=1)
    assert len(checks) == 1
    assert not checks[0].runtime and "native probe diverged" in checks[0].unrun
