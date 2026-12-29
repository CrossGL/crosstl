"""Fragment derivatives require varying inputs and independently observable pixels."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, probes, runner, rustgpu, validators
from tools.coverage import vulkan_derivatives as derivatives
from tools.coverage import vulkan_draws as draws
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type


def _feature(language="glsl", name="dFdxFine", width=3, crossgl="dFdxFine"):
    t = Type("float", (width,) if width > 1 else ())
    spelling = {"rust": ".dfdx_fine", "spirv": "dFdxFine"}.get(language, "")
    return Feature(
        language,
        "function",
        name,
        Signature(t, (Param(t),)),
        crossgl=crossgl,
        stage="fragment",
        spelling=spelling,
    )


@pytest.mark.parametrize(
    "language,name,width",
    [
        ("glsl", "dFdxFine", 3),
        ("hlsl", "ddx_fine", 2),
        ("slang", "ddx_fine", 2),
        ("rust", "Derivative::dfdx_fine", 1),
        ("spirv", "OpDPdxFine", 3),
        ("wgsl", "dpdxFine", 3),
    ],
)
def test_draws_require_a_matching_direct_row(language, name, width):
    feature = _feature(language, name, width)
    assert derivatives.supports(feature)
    assert "outp" not in derivatives.source(feature)
    assert "dFdxFine" in derivatives.source(feature, crossgl=True)
    assert derivatives.opcode(language, name) == "OpDPdxFine"
    row = Result(
        replace(feature, target=derivatives.profile(language, name)),
        "output",
        "supported",
    )
    assert draws.accepts(row)
    assert not draws.accepts(replace(row, direction=PAIR, into="spirv"))
    assert not draws.accepts(replace(row, reference="rust"))
    if language == "rust":
        assert row.rust_profile == rustgpu.FRAGMENT_DERIVATIVE
        assert not draws.accepts(replace(row, feature=feature))
    for changed in (
        replace(feature, stage="compute"),
        replace(feature, crossgl="dFdyFine"),
        replace(feature, category="extension"),
        replace(feature, spelling="other"),
        replace(feature, extension="other"),
        replace(feature, target="other"),
        replace(feature, signature=None),
        _feature(language, name, width + 1),
    ):
        assert not derivatives.supports(changed)


def test_color_slopes_change_at_quad_edges_and_keep_a_distinct_pixel_guard():
    import numpy as np

    def values(name):
        return draws.expected(name, "glsl").view("<f4").reshape(4, 4, 4)

    for name, slope in (
        ("dFdxFine", [2, -1, 4]),
        ("dFdy", [-1, 3, -2]),
        ("fwidthCoarse", [3, 4, 6]),
    ):
        pixels = values(name)
        assert len(set(pixels[:, :, 3].flat)) == 16
        for i, scale in enumerate((1, 2, 3, 4)):
            y, x = divmod(i, 2)
            quad = pixels[2 * y : 2 * y + 2, 2 * x : 2 * x + 2, :3]
            assert (quad == np.array(slope) * scale).all()
    assert not derivatives.keeps_mode("%2 = OpDPdxCoarse %1 %5", "OpDPdxFine")


def test_an_invalid_companion_cannot_erase_the_normal_row(monkeypatch):
    checked = Result(_feature(), "input", "supported", validator="glslangValidator")
    monkeypatch.setattr(
        runner, "_validated", lambda *a: validators.Verdict(False, "rejected")
    )
    result = runner._derivative_draw(checked)
    assert result.outcome == "supported" and not result.runtime and not result.sources
    assert "invalid native derivative draw" in result.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_vulkan_observes_gradient_direction_edges_mode_and_moved_pixels(tmp_path):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("needs the pinned GLSL and SPIR-V compilers")
    feature = _feature()
    rows = runner.run(
        [(feature, direction, "glsl") for direction in ("input", "output")],
        workers=1,
        keep=tmp_path,
    )
    assert all(row.outcome == "supported" and row.sources for row in rows)
    for row in rows:
        folder = tmp_path / ("glsl-" + row.direction) / feature.name
        assert (folder / "draw-native.frag").read_text() == row.sources[0]
        assert (folder / "draw-translated.frag").read_text() == row.sources[1]
        original = "probe.frag" if row.direction == "input" else "probe.cgl"
        lang = "glsl" if row.direction == "input" else "crossgl"
        assert (folder / original).read_text() == probes.build(feature, lang).source
        assert "outp" in (folder / original).read_text()
    output = rows[1]
    native, translated = output.sources

    def changed(old, new, *, both=False):
        assert old in translated
        ref = native.replace(old, new) if both else native
        if both:
            assert ref != native
        return replace(output, sources=(ref, translated.replace(old, new)))

    mutations = [
        changed("dFdxFine(", "dFdyFine("),
        changed("dFdxFine(", "fwidthFine("),
        changed("2.0 * floor(", "3.0 * floor("),
        changed("vec4(r,", "vec4(r, 1.0 + "),
        changed("dFdxFine(a)", "vec3(0.0)"),
        changed("dFdxFine(", "dFdxCoarse("),
        changed("8.0 * uv.x", "16.0 * uv.x", both=True),
    ]
    checked, used = execution.run([*rows, *mutations], "vulkan-lavapipe", workers=1)
    assert used == ["vulkan-lavapipe"]
    for row in checked[:2]:
        assert row.runtime == used[0] and row.outcome == "supported"
    for row, count in zip(checked[2:7], (48, 48, 24, 16, 48)):
        assert (
            row.outcome == "wrong"
            and execution.failure(row.detail) == execution.DIVERGED
        )
        assert f"{count} output words differ" in row.detail
    mode, both = checked[-2:]
    assert not mode.runtime and "derivative instruction" in mode.unrun
    assert not both.runtime and "pixel (0, 0)" in both.unrun
