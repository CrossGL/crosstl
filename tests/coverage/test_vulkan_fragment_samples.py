"""Check each sample independently, including samples the shader suppresses."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    lowering,
    runner,
    rustgpu,
    validators,
    vulkan_fragments,
)

from .construct_grammar import construct_feature


def test_sample_id_requires_the_capability_in_the_matching_compiler_profile():
    shader = "OpCapability Shader\n"
    core = (
        shader
        + 'OpCapability VulkanMemoryModel\nOpExtension "SPV_KHR_vulkan_memory_model"\n'
    )
    for plain, profile in [(shader, ""), (core, rustgpu.FRAGMENT_SAMPLE)]:
        module = plain + "OpCapability SampleRateShading\n"
        accepts = vulkan_fragments._supported_module
        assert accepts(module, profile, "sample-index")
        assert not accepts(plain, profile, "sample-index")
        assert not accepts(module, rustgpu.FRAGMENT_CORE, "sample-index")
        assert not accepts(module, profile, "sample-mask-input")
        assert not accepts(module + "OpCapability Geometry\n", profile, "sample-index")


@pytest.mark.parametrize("length", [256, 768, 1023, 1025])
def test_a_resolve_or_partial_sample_readback_is_not_a_comparison(tmp_path, length):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = {"status": "executed", "runtime": runtime.id, "device": runtime.expect}
    (tmp_path / "pixels.bin").write_bytes(bytes(length))
    outputs = {}
    evidence = vulkan_fragments._readback(
        tmp_path / "execute.json",
        record,
        "00000-native",
        outputs,
        "sample-index",
        runtime,
    )
    assert evidence["outcome"] == "harness-error" and not outputs


def _draw(name):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("the pinned GLSL and SPIR-V compilers are required")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    return row


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_an_unavailable_extraction_module_prevents_only_multisample_draws(monkeypatch):
    sample = _draw("sample-index")
    plain = _draw("fragment")
    fixture = vulkan_fragments._fixture

    def unavailable(path, shader):
        if path.suffix == ".frag":
            return None, "failed sample reader validation"
        return fixture(path, shader)

    monkeypatch.setattr(vulkan_fragments, "_fixture", unavailable)
    (missing, good), devices = execution.run(
        [sample, plain], "vulkan-lavapipe", workers=1
    )
    assert devices == ["vulkan-lavapipe"]
    assert good.runtime == devices[0] and good.outcome == "supported"
    assert not missing.runtime and "failed sample reader validation" in missing.unrun


def _change(source, name, omit=False):
    if name == "sample-index":
        token = "gl_SampleID"
        replacement = "0" if omit else "(gl_SampleID ^ 1)"
    elif name == "sample-mask-input":
        token = "gl_SampleMaskIn[0]"
        replacement = "0" if omit else "(gl_SampleMaskIn[0] >> 1)"
    else:
        token = next(
            line for line in source.splitlines() if "gl_SampleMask[0] =" in line
        )
        replacement = "" if omit else "gl_SampleMask[0] = 9;"
    assert token in source
    return source.replace(token, replacement)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "name, differences, first, sample, component",
    [
        # Both of these permutations would be invisible in an averaged resolve.
        ("sample-index", 64, 2, 0, 2),
        ("sample-mask-input", 32, 2, 0, 2),
        # Only the last sample is written in addition to the first.
        ("sample-mask", 64, 192, 3, 0),
    ],
)
def test_lavapipe_rejects_sample_permutations_and_writes_to_masked_samples(
    name, differences, first, sample, component
):
    row = _draw(name)
    native, translated = row.sources
    bad = _change(translated, name)
    controls = [
        (native, bad),
        (_change(native, name), bad),
        (native, _change(translated, name, omit=True)),
        (_change(native, name, omit=True), translated),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=values) for values in controls)],
        "vulkan-lavapipe",
        workers=1,
    )
    assert devices == ["vulkan-lavapipe"]
    good, wrong, both, removed, untrusted = checked
    assert good.runtime == devices[0] and good.outcome == "supported"
    assert wrong.outcome == "wrong" and wrong.runtime == devices[0]
    assert execution.failure(wrong.detail) == execution.DIVERGED
    assert f"{differences} output words differ. The first, word {first}" in wrong.detail
    assert not both.runtime
    assert f"sample {sample} pixel (0, 0) component {component}" in both.unrun
    assert removed.outcome == "wrong" and removed.runtime == devices[0]
    assert execution.failure(removed.detail) == execution.REBOUND
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
@pytest.mark.parametrize(
    "mode, differences, first, pixel",
    [
        ("sample", 128, 0, "sample 0 pixel (0, 0)"),
        ("centroid", 16, 76, "sample 1 pixel (3, 0)"),
    ],
)
def test_interpolation_tracks_each_standard_location_and_qualifier(
    mode, differences, first, pixel
):
    row = _draw(mode + "-interpolation")
    native, translated = row.sources

    def change(source, before, after):
        assert before in source
        return source.replace(before, after)

    def transpose(source):
        return change(source, "vec4(uv,", "vec4(uv.yx,")

    def smooth(source):
        return change(source, f"{mode} in vec2", "in vec2")

    controls = [
        (native, transpose(translated)),
        (transpose(native), transpose(translated)),
        (native, smooth(translated)),
        (smooth(native), translated),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=values) for values in controls)],
        "vulkan-lavapipe",
        workers=1,
    )
    assert devices == ["vulkan-lavapipe"]
    good, wrong, both, missing, untrusted = checked
    assert good.runtime == devices[0] and good.outcome == "supported"
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert f"{differences} output words differ. The first, word {first}" in wrong.detail
    assert not both.runtime and f"{pixel} component 0" in both.unrun
    assert (
        missing.outcome == "wrong"
        and execution.failure(missing.detail) == execution.REBOUND
    )
    assert "interpolation" in missing.detail
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun


@pytest.mark.parametrize("side", ["native", "translated"])
def test_other_centroid_positions_are_inconclusive_only_inside_the_covered_triangle(
    tmp_path, side
):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    record = {"status": "executed", "runtime": runtime.id, "device": runtime.expect}
    name = "centroid-interpolation"
    samples = vulkan_fragments.expected(name).view("<f4").reshape(-1, 4)
    assert tuple(samples[19]) == (0.96875, 0.09375, 0, 1)
    assert tuple(samples[44]) == (0.03125, 0.90625, 0, 1)
    assert sum(sample[2] == 0 for sample in samples) == 8

    def check(pixels):
        (tmp_path / "pixels.bin").write_bytes(pixels.tobytes())
        outputs = {}
        result = vulkan_fragments._readback(
            tmp_path / "execute.json", record, "00000-" + side, outputs, name, runtime
        )
        return result, outputs

    # Two admissible differences inside the top right and bottom left triangles.
    samples[19, 0] = 0.953125
    samples[44, 0] = 0.046875
    alternative, data = check(samples)
    assert not data and alternative["outcome"] == "unavailable"
    assert "within the covered triangle" in alternative["message"]
    for index, component, value in (
        (19, 0, 0.875),  # Right pixel center, outside the primitive.
        (19, 1, 0.3125),  # In the next pixel.
        (19, 0, 0.99609375),  # On the other side of the diagonal.
        (44, 0, 0.00390625),  # Opposite triangle on the other strip.
        (44, 0, float("nan")),
        (19, 2, -0.0),
        (44, 3, 0),
        (63, 0, 0),  # Write to an uncovered sample.
    ):
        wrong = samples.copy()
        wrong[index, component] = value
        result, data = check(wrong)
        assert data["00000-" + side].tobytes() == wrong.tobytes()
        if side == "native":
            assert result["outcome"] == "diverged"
        else:
            # The shared judge compares the full generated readback.
            assert result["outcome"] == "preserved"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_either_centroid_draw_can_choose_a_different_legal_location():
    row = _draw("centroid-interpolation")
    native, translated = row.sources

    def shifted(source):
        assert "vec4(uv," in source
        return source.replace("vec4(uv,", "vec4(uv + vec2(0.0, 0.03125),")

    other = [(shifted(native), translated), (native, shifted(translated))]
    checked, _ = execution.run(
        [replace(row, sources=pair) for pair in other], "vulkan-lavapipe", workers=1
    )
    for result, side in zip(checked, ["its native probe", "the translation"]):
        assert not result.runtime and result.outcome == "supported"
        assert side in result.unrun and "within the covered triangle" in result.unrun
