"""Read the reported procedural hit kind through the original closest-hit stage."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, vulkan_draws
from tools.coverage.model import PAIR, Result, Signature, Type

from .hit_queries import check_packed_query, query_feature


@pytest.mark.parametrize("language,other", [("hlsl", "slang"), ("slang", "hlsl")])
@pytest.mark.parametrize(
    "name,alias",
    [
        ("HitKind", "gl_HitKindEXT"),
        ("RayFlags", "gl_IncomingRayFlagsEXT"),
        ("InstanceID", "gl_InstanceCustomIndexEXT"),
        ("InstanceIndex", "gl_InstanceID"),
        ("GeometryIndex", "gl_GeometryIndexEXT"),
        ("PrimitiveIndex", "gl_PrimitiveID"),
    ],
)
def test_only_matching_closest_hit_functions_get_unsigned_queries(
    language, other, name, alias
):
    feature = query_feature(name, language)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    pair = replace(row, direction=PAIR, into=other)
    assert vulkan_draws.accepts(row) and execution.executable(row)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    assert vulkan_draws.accepts(pair) and execution.executable(pair)
    for bad in (
        replace(feature, stage="any-hit"),
        replace(feature, category="graphics"),
        replace(feature, language="wgsl"),
        replace(feature, group=""),
        replace(feature, signature=Signature(Type("int"), ())),
        replace(feature, crossgl=alias),
        replace(feature, target="hlsl"),
        replace(feature, extension="other"),
        replace(feature, counterpart=feature.signature),
    ):
        assert not vulkan_draws.accepts(replace(row, feature=bad))
        assert not vulkan_draws.supports(bad, paired=True, translated=True)
    for bad in (
        replace(pair, reference="hlsl"),
        replace(pair, into="spirv"),
        replace(pair, into=language),
        replace(pair, direction="input"),
        replace(pair, partner_target="hlsl"),
    ):
        assert not vulkan_draws.accepts(bad)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_hit_kind_checks_both_reports_and_the_masked_miss(tmp_path):
    # Bit six is clear only in 29, and bit two is clear only in 98.
    check_packed_query(
        tmp_path, "HitKind", "HitKindKHR", bits=(64, 4), substitute="29u"
    )
