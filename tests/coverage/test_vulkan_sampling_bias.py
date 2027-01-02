"""An explicit bias must alter mip selection for both rust-gpu spellings."""

import os
import struct
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, probes, runner, validators
from tools.coverage import vulkan_sampling as sampling
from tools.coverage.model import Feature, Param, Signature, Type

_RUNTIME = runtimes.RUNTIMES["vulkan-lavapipe"]


def _feature(wrapped):
    color = Type("float", (4,))
    xy = Param(Type("float", (2,)))
    bias = Param(Type("float"))
    args = (
        Param(Type.other("Image!(2D, type=f32, sampled)")),
        Param(Type.other("Sampler")),
        xy,
        Param(Type.other("SampleParams(bias)")) if wrapped else bias,
    )
    return Feature(
        "rust",
        "function",
        "Image::sample_with(bias)" if wrapped else "Image::sample_bias",
        Signature(color, args),
        group="image",
        stage="fragment",
        crossgl="texture",
        spelling=".sample_with" if wrapped else ".sample_bias",
        counterpart=Signature(color, (Param(Type.other("sampler2D")), xy, bias)),
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_preserve_the_named_bias_operation_and_third_input(wrapped):
    feature = _feature(wrapped)
    assert sampling.supports(feature)
    assert not sampling.supports(replace(feature, spelling=".sample"))
    assert not sampling.supports(
        replace(feature, signature=_feature(not wrapped).signature)
    )
    assert not sampling.supports(replace(feature, name="Image::sample_with(lod)"))
    native = sampling.gradient(probes.DIALECTS, feature)
    crossgl = sampling.gradient(probes.DIALECTS, feature, crossgl=True)
    if wrapped:
        assert (
            "u0.sample_with(*u1, coord, spirv_std::image::sample_with::bias(fin[i + 2]))"
            in native
        )
        assert "use spirv_std::image::ImageWithMethods;" in native
    else:
        assert "u0.sample_bias(*u1, coord, fin[i + 2])" in native
    assert "texture(u0, coord, fin[i + 2u])" in crossgl


def test_observe_opposite_bias_transitions_at_fixed_coordinates(tmp_path):
    # Each pair changes only the bias. The same texels appear on opposite
    # sides of the transition as the fixed vertex shader doubles the slope.
    expected = [
        (0, 1, 0, (3, 13, 13)),
        (1, 0, 0, (12, 10, 10)),
        (1, 1, 1, (2, 3, 3)),
        (2, 0, 1, (2, 3, 3)),
        (2, -1, 0, (12, 10, 10)),
    ]
    schedule = sampling._BIASED_DRAWS
    assert len(schedule) == len(expected)
    guard = struct.pack("<32I", *(0x7F000000 + i for i in range(32)))
    launches, results, colors = [], {}, []
    for draw, (slope, bias, level, tiles) in zip(schedule, expected):
        assert (draw.texels_per_pixel, draw.bias, draw.level) == (slope, bias, level)
        for frame, tile in zip(sampling._FRAMES, tiles):
            path = tmp_path / str(len(launches)) / "execute.json"
            path.parent.mkdir()
            x, y, seed = frame
            uv = struct.pack("<4f", (x + 0.5) / 4, (y + 0.5) / 4, bias, 13)
            rgba = [
                ((28 * tile + 7 * i + 29 * seed + 5 * level) % 61) / 8 + 0.0625
                for i in range(4)
            ]
            colors.append(struct.pack("<4f", *rgba))
            (path.parent / "input.bin").write_bytes(uv + guard)
            (path.parent / "output.bin").write_bytes(colors[-1] + guard)
            (path.parent / "pixels.bin").write_bytes(
                bytes(16) + struct.pack("<4f", -11, -12, -13, -14) * 15
            )
            launches.append((draw, frame, path))
            results[path] = dict(
                status="executed",
                runtime=_RUNTIME.id,
                device=_RUNTIME.expect,
                api="1.3",
            )
    assert len(set(colors)) == 9
    assert colors[3:6] == colors[12:] and colors[6:9] == colors[9:12]
    assert sampling._readback(_RUNTIME, launches, results)[0] is None
    words, verdict = sampling._readback(_RUNTIME, launches, results, schedule=schedule)
    assert verdict["outcome"] == "preserved" and len(words) == 15 * 136
    for index, expected_level in [(6, 1), (12, 0)]:
        # Replay the unbiased texel at the same slope to simulate a lost bias.
        path = launches[index][2].parent / "output.bin"
        path.write_bytes(colors[index - 3] + guard)
        words, verdict = sampling._readback(
            _RUNTIME, launches, results, schedule=schedule
        )
        assert words is None and verdict["outcome"] == "diverged"
        assert f"Mip {expected_level}" in verdict["message"]
        path.write_bytes(colors[index] + guard)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_bias_draws_compile_and_sample_on_lavapipe():
    if not runtimes.provision(_RUNTIME).available:
        pytest.skip("requires lavapipe")
    if not (
        lowering.can_lower("rust")
        and lowering.can_lower("glsl")
        and validators.available("spirv")
    ):
        pytest.skip("requires rust-gpu, glslang and SPIR-V tools")
    rows = runner.run(
        [
            (_feature(wrapped), direction, "rust")
            for wrapped in (False, True)
            for direction in ("input", "output")
        ],
        workers=1,
    )
    assert len(rows) == 4 and all(execution.executable(row) for row in rows)
    # Both calls can produce identical SPIR-V. Verify the named Rust methods
    # before relying on their disassembly or the rendered texels.
    for row in rows:
        feature = _feature(row.feature.name == "Image::sample_with(bias)")
        assert row.sources[0] == probes.build(feature, "rust").source
        assert row.companion_sources[0] == sampling.gradient(probes.DIALECTS, feature)
        for source in (row.sources[0], row.companion_sources[0]):
            assert f"u0{feature.spelling}(" in source
            if feature.spelling == ".sample_with":
                assert "spirv_std::image::sample_with::bias(" in source
    checked, used = execution.run(rows, _RUNTIME.id, workers=1)
    assert len(checked) == len(rows) and used == [_RUNTIME.id]
    assert all(
        item.outcome == "supported" and item.runtime == _RUNTIME.id for item in checked
    )
    cleared, used = execution.run(checked, "none")
    assert not used and all(not row.runtime and row.unrun for row in cleared)
