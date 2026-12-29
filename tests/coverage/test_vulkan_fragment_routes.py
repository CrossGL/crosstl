"""Verify nonzero layer and viewport routing and untouched attachment regions."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, runner, validators, vulkan_fragments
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
    accepts = vulkan_fragments._supported_module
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
    assert not vulkan_fragments.accepts(
        replace(row, feature=replace(feature, language="wgsl"))
    )
    assert not vulkan_fragments.accepts(replace(row, direction=PAIR, into="wgsl"))


def test_unwritten_regions_of_both_layers_keep_the_clear_color(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = {"status": "executed", "runtime": runtime.id, "device": runtime.expect}
    words = vulkan_fragments.expected("layer")
    assert len(words) == 128
    for plane, x in [(0, 3), (1, 0)]:
        wrong = words.copy()
        wrong[64 * plane + 4 * x] = 0
        (tmp_path / "pixels.bin").write_bytes(wrong.tobytes())
        evidence = vulkan_fragments._readback(
            tmp_path / "execute.json", record, "00000-native", {}, "layer", runtime
        )
        assert evidence["outcome"] == "diverged"
        assert f"layer {plane} pixel ({x}, 0)" in evidence["comparison"]["reason"]
    (tmp_path / "pixels.bin").write_bytes(words[:64].tobytes())
    evidence = vulkan_fragments._readback(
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
