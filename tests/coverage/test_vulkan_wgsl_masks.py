"""Run both directions of WGSL SampleMask through unmodified Naga HLSL and DXC."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import execution, lowering, report, runner, validators, vulkan_draws
from tools.coverage.model import Result

from .construct_grammar import construct_feature


def test_only_wgsl_mask_draws_report_the_extra_compiler(monkeypatch):
    monkeypatch.setattr(validators, "version", lambda tool: "version of " + tool)
    feature = construct_feature("wgsl", "sample-mask-input")
    row = Result(feature, "output", "supported", runtime="vulkan-lavapipe")
    data = report.build([row], ["wgsl"], ["output"], execute=True)
    assert {"naga", "tint", "dxc", "spirv-val"} <= data["validators"].keys()
    plain = replace(row, feature=construct_feature("wgsl", "sample-index"))
    assert "dxc" not in vulkan_draws.tools([plain])
    assert "dxc" not in vulkan_draws.tools([replace(row, runtime="")])


def test_missing_dxc_never_counts_as_a_mask_readback(monkeypatch):
    monkeypatch.setattr(lowering, "can_lower", lambda language: language != "hlsl")
    text, reason = vulkan_draws._lower_wgsl_mask("unused", 0)
    assert not text and "dxc" in reason


def test_naga_input_location_is_checked_before_dxc_assigns_zero(monkeypatch):
    hlsl = """struct FragmentInput_shade {
    float2 uv : LOC5;
};
float4 shade(FragmentInput_shade data) : SV_Target0 { return 1.0; }
"""

    def compile_naga(args, folder):
        assert args[1:] == ["--shader-model", "60", "probe.wgsl", "probe.hlsl"]
        assert Path(folder, "probe.wgsl").read_text() == "original"
        Path(folder, "probe.hlsl").write_text(hlsl)
        return validators.Verdict(True, "")

    def compile_dxc(language, text, symbol, **options):
        assert (language, text, symbol) == ("hlsl", hlsl, "shade")
        assert options == {"stage": "fragment", "debug": False, "keep_bindings": True}
        return "compiled", ""

    monkeypatch.setattr(validators, "command", lambda name: (name,))
    monkeypatch.setattr(validators, "run", compile_naga)
    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(lowering, "lower", compile_dxc)
    assert vulkan_draws._lower_wgsl_mask("original", 5) == ("compiled", "")
    with pytest.raises(InterfaceChanged, match="location 0"):
        vulkan_draws._lower_wgsl_mask("original", 0)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name, different", [("sample-mask", 64), ("sample-mask-input", 32)]
)
def test_a_wgsl_mask_changes_each_sample_independently(name, different):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not all(
        lowering.can_lower(lang) for lang in ("wgsl", "hlsl", "glsl")
    ) or not validators.available("spirv"):
        pytest.skip("the pinned WGSL, HLSL, GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("wgsl", name), "wgsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources

    def changed(code):
        token, replacement = (
            ("mask & 1u", "mask & 2u")
            if name == "sample-mask-input"
            else ("mask = 1u;", "mask = 9u;")
        )
        assert token in code
        return code.replace(token, replacement)

    def moved(code):
        assert "@location(0) uv" in code
        return code.replace("@location(0) uv", "@location(5) uv")

    controls = [
        (native, changed(translated)),
        (changed(native), changed(translated)),
        (native, moved(translated)),
        (moved(native), translated),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=data) for data in controls)],
        "vulkan-lavapipe",
        workers=1,
    )
    good, wrong, both, rebound, invalid = checked
    assert devices == ["vulkan-lavapipe"]
    assert good.outcome == "supported" and good.runtime == devices[0]
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert "as SPIR-V from naga and dxc" in wrong.detail
    assert f"{different} output words differ" in wrong.detail
    sample = 0 if name == "sample-mask-input" else 3
    assert not both.runtime and f"sample {sample} pixel" in both.unrun
    assert (
        rebound.outcome == "wrong"
        and execution.failure(rebound.detail) == execution.REBOUND
    )
    assert not invalid.runtime and "interface-changed" in invalid.unrun
