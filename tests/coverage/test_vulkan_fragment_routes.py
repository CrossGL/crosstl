"""Verify nonzero layer and viewport routing and untouched attachment regions."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, runner, validators, vulkan_draws
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


@pytest.mark.parametrize(
    "name, legacy, dedicated",
    [
        ("layer", "Geometry", "ShaderLayer"),
        ("viewport-index", "MultiViewport", "ShaderViewportIndex"),
    ],
)
def test_each_route_requires_its_own_capability_and_a_real_template(
    name, legacy, dedicated
):
    shader = "OpCapability Shader\n"
    accepts = vulkan_draws._supported_module
    assert not accepts(shader, "", name)
    for capability in (legacy, dedicated):
        module = shader + f"OpCapability {capability}\n"
        assert accepts(module, "", name)
        assert not accepts(module, "", "fragment")
        assert not accepts(module + "OpCapability GeometryStreams\n", "", name)
    assert not accepts(
        shader + f"OpCapability {legacy}\nOpCapability {dedicated}\n", "", name
    )
    feature = construct_feature("glsl", name)
    row = Result(feature, "input", "supported", sources=("reference", "translation"))
    assert execution.executable(row)
    assert not vulkan_draws.accepts(
        replace(row, feature=replace(feature, language="wgsl"))
    )
    assert not vulkan_draws.accepts(replace(row, direction=PAIR, into="wgsl"))


def test_unwritten_regions_of_both_layers_keep_the_clear_color(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = {"status": "executed", "runtime": runtime.id, "device": runtime.expect}
    words = vulkan_draws.expected("layer")
    assert len(words) == 128
    for plane, x in [(0, 3), (1, 0)]:
        wrong = words.copy()
        wrong[64 * plane + 4 * x] = 0
        (tmp_path / "pixels.bin").write_bytes(wrong.tobytes())
        evidence = vulkan_draws._readback(
            tmp_path / "execute.json", record, "00000-native", {}, "layer", runtime
        )
        assert evidence["outcome"] == "diverged"
        assert f"layer {plane} pixel ({x}, 0)" in evidence["comparison"]["reason"]
    (tmp_path / "pixels.bin").write_bytes(words[:64].tobytes())
    evidence = vulkan_draws._readback(
        tmp_path / "execute.json", record, "00000-native", {}, "layer", runtime
    )
    assert evidence["outcome"] == "harness-error"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name, builtin, word, plane",
    [
        ("layer", "gl_Layer", 74, "layer 1"),
        ("viewport-index", "gl_ViewportIndex", 10, "color 0"),
    ],
)
def test_the_second_destination_cannot_collapse_to_zero(name, builtin, word, plane):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources

    def mask(source):
        # Keep a genuine index read, but make both 0 and 1 compute zero.
        assert builtin in source
        return source.replace(builtin, f"({builtin} & 2)")

    controls = [
        (native, mask(translated)),
        (mask(native), mask(translated)),
        (native, translated.replace(builtin, "0")),
        (native.replace(builtin, "0"), translated),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=values) for values in controls)],
        "vulkan-lavapipe",
        workers=1,
    )
    assert devices == ["vulkan-lavapipe"]
    good, wrong, both, missing, untrusted = checked
    assert good.outcome == "supported" and good.runtime == devices[0]
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert f"8 output words differ. The first, word {word}" in wrong.detail
    assert not both.runtime and f"{plane} pixel (2, 0) component 2" in both.unrun
    assert (
        missing.outcome == "wrong"
        and execution.failure(missing.detail) == execution.REBOUND
    )
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun


def test_multiview_requires_its_own_capability_and_template():
    module = "OpCapability Shader\nOpCapability MultiView\n"
    accepts = vulkan_draws._supported_module
    assert accepts(module, "", "view-index")
    extended = module + 'OpExtension "SPV_KHR_multiview"\n'
    assert accepts(extended, "", "view-index", language="spirv")
    assert accepts("; Version: 1.3\n" + module, "", "view-index", language="spirv")
    assert not accepts("; Version: 1.2\n" + module, "", "view-index", language="spirv")
    assert not accepts(extended, "", "view-index", language="rust")
    assert not accepts(
        extended.replace("multiview", "shader_draw_parameters"),
        "",
        "view-index",
        language="spirv",
    )
    for wrong in ("Geometry", "ShaderLayer", "MultiViewport"):
        assert not accepts(module.replace("MultiView", wrong), "", "view-index")
    for name in ("fragment", "layer", "viewport-index"):
        assert not accepts(module, "", name)
    feature = construct_feature("glsl", "view-index")
    row = Result(feature, "input", "supported", sources=("reference", "translation"))
    assert execution.executable(row)
    assert not vulkan_draws.accepts(
        replace(row, feature=replace(feature, language="wgsl"))
    )
    assert not vulkan_draws.accepts(replace(row, direction=PAIR, into="wgsl"))


def test_multiview_checks_each_guard_row_and_rejects_missing_planes(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = {"status": "executed", "runtime": runtime.id, "device": runtime.expect}
    words = vulkan_draws.expected("view-index")
    assert len(words) == 192

    def verdict(data):
        (tmp_path / "pixels.bin").write_bytes(data.tobytes())
        return vulkan_draws._readback(
            tmp_path / "execute.json", record, "00000-native", {}, "view-index", runtime
        )

    for plane in range(3):
        wrong = words.copy()
        wrong[64 * plane + 48] = 0
        evidence = verdict(wrong)
        assert evidence["outcome"] == "diverged"
        assert f"view {plane} pixel (0, 3)" in evidence["comparison"]["reason"]
    for count in (0, 64, 128, 191):
        assert verdict(words[:count])["outcome"] == "harness-error"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_view_index_distinguishes_the_second_and_third_views():
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", "view-index"), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    assert "gl_ViewID_OVR" in native and "gl_ViewIndex" in translated
    # The generated shader selects GL_EXT_multiview on Vulkan. Both mutations
    # read the real index but collapse just one of the nonzero views.
    second = translated.replace("gl_ViewIndex", "(gl_ViewIndex & 2)")
    third = translated.replace("gl_ViewIndex", "(gl_ViewIndex & 1)")
    controls = [
        (native, second),
        (native, third),
        (native.replace("gl_ViewID_OVR", "(gl_ViewID_OVR & 1u)"), third),
        (native, translated.replace("gl_ViewIndex", "0")),
        (native.replace("gl_ViewID_OVR", "0u"), translated),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=values) for values in controls)],
        "vulkan-lavapipe",
        workers=1,
    )
    assert devices == ["vulkan-lavapipe"]
    good, wrong_second, wrong_third, both, missing, untrusted = checked
    assert good.outcome == "supported" and good.runtime == devices[0]
    for wrong, word in ((wrong_second, 66), (wrong_third, 130)):
        assert wrong.outcome == "wrong"
        assert execution.failure(wrong.detail) == execution.DIVERGED
        assert f"12 output words differ. The first, word {word}" in wrong.detail
    assert not both.runtime and "view 2 pixel (0, 0) component 2" in both.unrun
    assert (
        missing.outcome == "wrong"
        and execution.failure(missing.detail) == execution.REBOUND
    )
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun
