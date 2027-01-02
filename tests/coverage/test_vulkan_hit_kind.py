"""Read the reported procedural hit kind through the original closest-hit stage."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, vulkan_draws
from tools.coverage.model import PAIR, Result, Signature, Type

from .hit_queries import query_feature, query_rows


@pytest.mark.parametrize("language,other", [("hlsl", "slang"), ("slang", "hlsl")])
def test_only_matching_closest_hit_functions_get_kind_launches(language, other):
    feature = query_feature("HitKind", language)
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
        replace(feature, crossgl="gl_HitKindEXT"),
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
    runtime, rows = query_rows(tmp_path, "HitKind")
    assert len(rows) == 6

    # Bit six is clear only in 29, and bit two is clear only in 98.
    # A translation that forces either bit must fail on exactly that launch.
    def forced(row, bit, *, both=False):
        native, translated = row.sources
        old = str(0x3F800000)
        new = str(0x3F800000 | bit)
        assert old in translated
        if both:
            assert "0x3f800000u" in native
            native = native.replace("0x3f800000u", new + "u")
        return replace(row, sources=(native, translated.replace(old, new)))

    native, translated = rows[1].sources
    checks, used = execution.run(
        [
            *rows,
            forced(rows[2], 64),
            forced(rows[5], 4),
            forced(rows[0], 4, both=True),
            replace(rows[1], sources=(native, translated.replace("HitKind()", "29u"))),
        ],
        runtime.id,
        workers=1,
    )
    assert used == [runtime.id]
    assert len(checks) == 10
    for row in checks[:6]:
        assert row.runtime == runtime.id and row.outcome == "supported"
    for row, seed in zip(checks[6:8], ("9.25", "-5.0")):
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert f"Reply {seed}, caller word 3" in row.detail
    assert not checks[8].runtime and "native probe diverged" in checks[8].unrun
    assert not checks[9].runtime and "HitKindKHR" in checks[9].unrun
