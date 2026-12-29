"""Only a compiler profile with known Vulkan device requirements may run these Rust shaders."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    lowering,
    report,
    runner,
    rustgpu,
    validators,
    vulkan_draws,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


@pytest.mark.parametrize("name", sorted(rustgpu.FRAGMENT_PROFILES))
def test_the_draw_profile_is_required_at_either_end_of_a_comparison(name):
    native = construct_feature("rust", name)
    partner = construct_feature("glsl", name)
    profile = {
        "primitive-id": rustgpu.FRAGMENT_PRIMITIVE,
        "layer": rustgpu.FRAGMENT_PRIMITIVE,
        "viewport-index": rustgpu.FRAGMENT_VIEWPORT,
        "view-index": rustgpu.FRAGMENT_MULTIVIEW,
        "stencil-export": rustgpu.FRAGMENT_STENCIL,
        "sample-index": rustgpu.FRAGMENT_SAMPLE,
    }.get(name, rustgpu.FRAGMENT_CORE)
    assert native.target == profile
    assert construct_feature("rust", "vertex").target != profile
    row = Result(native, "input", "supported", sources=("native", "translation"))
    for match in (
        row,
        replace(row, direction=PAIR, into="glsl"),
        replace(
            row, feature=partner, direction=PAIR, into="rust", partner_target=profile
        ),
    ):
        assert execution.executable(match)
        assert report._verdict(match)["rust_profile"] == profile
    for wrong in rustgpu.FRAGMENT_FLAGS.keys() - {profile}:
        assert not execution.executable(
            replace(row, feature=replace(native, target=wrong))
        )
    plain = replace(native, target="")
    assert not execution.executable(replace(row, feature=plain))
    assert not execution.executable(
        replace(row, direction=PAIR, feature=partner, into="rust")
    )
    assert not execution.executable(
        replace(
            row,
            direction=PAIR,
            feature=partner,
            into="rust",
            partner_target=rustgpu.OPTIMIZED,
        )
    )


def test_the_rust_profile_cannot_supply_a_missing_interpolation_template():
    feature = construct_feature("glsl", "noperspective-interpolation")
    row = Result(
        feature,
        PAIR,
        "supported",
        into="rust",
        partner_target=rustgpu.FRAGMENT_CORE,
        sources=("native", "translation"),
    )
    assert not execution.executable(row)
    assert not vulkan_draws.supports(
        replace(feature, language="rust", target=rustgpu.FRAGMENT_CORE)
    )


def test_an_unsupported_extension_or_capability_is_never_accepted():
    shader = "OpCapability Shader\n"
    core = (
        shader
        + 'OpCapability VulkanMemoryModel\nOpExtension "SPV_KHR_vulkan_memory_model"\n'
    )
    for profile, valid in [("", shader), (rustgpu.FRAGMENT_CORE, core)]:
        assert vulkan_draws._supported_module(valid, profile)
        assert not vulkan_draws._supported_module(
            valid + "OpCapability Geometry\n", profile
        )
        assert not vulkan_draws._supported_module(
            valid + 'OpExtension "SPV_KHR_ray_tracing"\n', profile
        )
    for plain, profile in [(shader, ""), (core, rustgpu.FRAGMENT_PRIMITIVE)]:
        module = plain + "OpCapability Geometry\n"
        assert vulkan_draws._supported_module(module, profile, "primitive-id")
        assert not vulkan_draws._supported_module(plain, profile, "primitive-id")
        assert not vulkan_draws._supported_module(
            module + "OpCapability GeometryStreams\n", profile, "primitive-id"
        )
        assert not vulkan_draws._supported_module(
            module, rustgpu.FRAGMENT_CORE, "primitive-id"
        )
    assert not vulkan_draws._supported_module(core, "")
    assert not vulkan_draws._supported_module(shader, rustgpu.FRAGMENT_CORE)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_rust_gpu_draw_distinguishes_both_faces_and_checks_the_reference():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    if not runtimes.provision(runtime).available:
        pytest.skip("requires lavapipe")
    if not (
        lowering.can_lower("rust")
        and lowering.can_lower("glsl")
        and validators.available("spirv")
    ):
        pytest.skip("requires rust-gpu, glslang and SPIR-V tools")
    feature = construct_feature("rust", "front-facing")
    row = runner.run_output(feature, "rust")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    wrong = translated.replace("if input.front {", "if !input.front {")
    reversed_native = native.replace("if front {", "if !front {")
    assert wrong != translated and reversed_native != native
    [good, bad, invalid], used = execution.run(
        [
            row,
            replace(row, sources=(native, wrong)),
            replace(row, sources=(reversed_native, wrong)),
        ],
        runtime.id,
    )
    assert used == [runtime.id]
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        bad.outcome == "wrong" and execution.failure(bad.detail) == execution.DIVERGED
    )
    assert not invalid.runtime and "its native probe diverged" in invalid.unrun
