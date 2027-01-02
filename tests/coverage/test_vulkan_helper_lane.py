"""Observe the Slang function's return value on visible and neighboring lanes."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, probes, runner, validators
from tools.coverage import vulkan_draws as draws
from tools.coverage import vulkan_projections as projections
from tools.coverage.model import PAIR, Feature, Result, Signature, Type

_SLANG = Feature(
    "slang",
    "function",
    "IsHelperLane",
    Signature(Type("bool"), ()),
    group="hlsl",
    crossgl="IsHelperLane",
    stage="fragment",
)


def test_only_the_direct_slang_fragment_function_gets_a_helper_draw():
    row = Result(_SLANG, "input", "supported")
    assert draws.accepts(row) and draws.accepts(replace(row, direction="output"))
    hlsl = replace(_SLANG, language="hlsl", group="intrinsics", stage="compute")
    assert not projections.supports(_SLANG, paired=True)
    assert not projections.partners(_SLANG, hlsl)
    assert not projections.partners(hlsl, _SLANG)
    for other in (
        hlsl,
        replace(hlsl, stage="fragment"),
        replace(_SLANG, stage="compute"),
        replace(_SLANG, name="helper-invocation"),
        replace(_SLANG, category="graphics"),
        replace(_SLANG, signature=Signature(Type("int"), ())),
        replace(_SLANG, target="hlsl"),
        replace(_SLANG, crossgl="gl_HelperInvocation"),
    ):
        assert not draws.accepts(replace(row, feature=other))
    for invalid in (
        replace(row, direction=PAIR, into="hlsl"),
        replace(row, feature=hlsl, direction=PAIR, into="slang"),
        replace(row, into="slang"),
        replace(row, reference="hlsl"),
        replace(row, partner_target="hlsl"),
    ):
        assert not draws.accepts(invalid)


def test_only_the_two_strip_centers_report_a_helper_on_their_respective_axis():
    pixels = draws.expected(_SLANG.name, "slang").view("<f4").reshape(4, 4, 4)
    for y in range(4):
        for x in range(4):
            if (x, y) == (0, 1):
                expected = (0.25, -1, 3, 0)
            elif (x, y) == (2, 3):
                expected = (0.75, -1, 0, 3)
            elif (x, y) in ((0, 0), (0, 2)):
                expected = (0.25, -1, 0, 0)
            elif (x, y) in ((1, 3), (3, 3)):
                expected = (0.75, -1, 0, 0)
            else:
                expected = (-11, -12, -13, -14)
            assert tuple(pixels[y, x]) == expected


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_slang_helper_call_exposes_each_axis_on_lavapipe(tmp_path):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not all(lowering.can_lower(lang) for lang in ("slang", "glsl")):
        pytest.skip("needs slangc and glslang")
    if not validators.available("spirv"):
        pytest.skip("needs SPIR-V tools")
    rows = runner.run(
        [(_SLANG, direction, "slang") for direction in ("input", "output")],
        workers=1,
        keep=tmp_path,
    )
    assert len(rows) == 2
    for row in rows:
        assert row.outcome == "supported" and draws.accepts(row)
        folder = tmp_path / ("slang-" + row.direction) / _SLANG.name
        language = "crossgl" if row.direction == "output" else "slang"
        original = probes.build(_SLANG, language)
        assert "outp" in original.source
        assert (folder / ("probe" + original.suffix)).read_text() == original.source
        for side, text in zip(("native", "translated"), row.sources):
            assert "IsHelperLane()" in text and "StructuredBuffer" not in text
            assert (folder / f"draw-{side}.slang").read_text() == text
    basis = tmp_path / "slang-output" / _SLANG.name / "draw-probe.cgl"
    assert "IsHelperLane()" in basis.read_text()

    def swap(text):
        assert "ddx(" in text and "ddy(" in text
        return (
            text.replace("ddx(", "TEMP(")
            .replace("ddy(", "ddx(")
            .replace("TEMP(", "ddy(")
        )

    native, translated = rows[0].sources
    original, output = rows[1].sources
    assert "2.0" in output
    checks, used = execution.run(
        [
            *rows,
            replace(rows[0], sources=(native, swap(translated))),
            replace(rows[1], sources=(original, output.replace("2.0", "3.0"))),
            replace(
                rows[0], sources=(native, translated.replace("IsHelperLane()", "false"))
            ),
            replace(rows[1], sources=(swap(original), swap(output))),
        ],
        "vulkan-lavapipe",
        workers=1,
    )
    assert used == ["vulkan-lavapipe"]
    direct, generated, axes, helper, missing, both = checks
    for result in (direct, generated):
        assert result.outcome == "supported" and result.runtime == used[0]
    for result, count in ((axes, 4), (helper, 2)):
        assert result.outcome == "wrong" and result.runtime == used[0]
        assert execution.failure(result.detail) == execution.DIVERGED
        assert f"{count} output words differ" in result.detail
    assert execution.failure(missing.detail) == execution.REBOUND
    assert "OpIsHelperInvocationEXT" in missing.detail
    assert not both.runtime and "its native probe diverged" in both.unrun
