"""Projected texture reads must use the divisor for both texel and mip selection."""

import os
import struct
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, probes, runner, validators
from tools.coverage import vulkan_sampling as sampling
from tools.coverage.model import Feature, Param, Signature, Type

_METHOD = "sample_with_project_coordinate"


def _feature(biased):
    color = Type("float", (4,))
    position = Param(Type("float", (3,)))
    inputs = (
        Param(Type.other("Image!(2D, type=f32, sampled)")),
        Param(Type.other("Sampler")),
        position,
    )
    counterpart = (Param(Type.other("sampler2D")), position)
    if biased:
        inputs += (Param(Type.other("SampleParams(bias)")),)
        counterpart += (Param(Type("float")),)
    return Feature(
        "rust",
        "function",
        "Image::" + _METHOD + ("_with(bias)" if biased else ""),
        Signature(color, inputs),
        group="image",
        stage="fragment",
        crossgl="textureProj",
        spelling="." + _METHOD + ("_with" if biased else ""),
        counterpart=Signature(color, counterpart),
    )


@pytest.mark.parametrize("biased", [False, True])
def test_only_the_two_numerators_vary(biased):
    feature = _feature(biased)
    assert sampling.supports(feature)
    assert not sampling.supports(replace(feature, crossgl="texture"))
    assert not sampling.supports(replace(feature, spelling=".sample"))
    assert not sampling.supports(
        replace(feature, counterpart=_feature(not biased).counterpart)
    )
    native = sampling.gradient(probes.DIALECTS, feature)
    crossgl = sampling.gradient(probes.DIALECTS, feature, crossgl=True)
    assert "Vec3::new(fin[i] + uv.x, fin[i + 1] + uv.y, fin[i + 2])" in native
    assert "vec3(fin[i] + input.uv.x, fin[i + 1u] + input.uv.y, fin[i + 2u])" in crossgl
    if biased:
        assert (
            "u0.sample_with_project_coordinate_with(*u1, coord, spirv_std::image::sample_with::bias(fin[i + 3]))"
            in native
        )
        assert "textureProj(u0, coord, fin[i + 3u])" in crossgl
    else:
        assert "u0.sample_with_project_coordinate(*u1, coord)" in native
        assert "textureProj(u0, coord)" in crossgl


@pytest.mark.parametrize("biased", [False, True])
def test_projection_precedes_wrapping_and_mip_selection(biased):
    # The first coordinate and the repeated one each return a distinct texel
    # under every condition. A division after wrapping fails the second case.
    bias = 0 if biased else None
    expected = [
        (0, 1, 1 if biased else None, 0, (7, 2, 2)),
        (0, 2, 1 if biased else None, 0, (1, 9, 9)),
        (2, 1, bias, 1, (0, 3, 3)),
        (2, 2, bias, 0, (2, 5, 5)),
    ]
    if biased:
        expected += [(2, 1, -1, 0, (0, 15, 15)), (2, 2, 1, 1, (1, 0, 0))]
    schedule = sampling._PROJECTED_BIAS if biased else sampling._PROJECTED_DRAWS
    assert len(schedule) == len(expected)
    results = [set() for _ in range(3)]
    for draw, (slope, q, amount, level, tiles) in zip(schedule, expected):
        assert (draw.texels_per_pixel, draw.divisor, draw.bias, draw.level) == (
            slope,
            q,
            amount,
            level,
        )
        assert draw.frames == ((3, 1, 0), (-6, 4, 0), (-6, 4, 1))
        for frame, tile, values in zip(draw.frames, tiles, results):
            x, y, seed = frame
            packed = struct.pack(
                "<4f", (x + 0.5) / 4, (y + 0.5) / 4, q, amount if biased else 13
            )
            assert sampling._coordinates(frame, draw) == packed + sampling._GUARD
            rgba = [
                ((28 * tile + 7 * i + 29 * seed + 5 * level) % 61) / 8 + 0.0625
                for i in range(4)
            ]
            actual = sampling._value(frame, draw)
            assert actual == struct.pack("<4f", *rgba)
            values.add(actual)
    assert all(len(v) == len(expected) for v in results)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_projected_fragments_on_lavapipe():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    if not runtimes.provision(runtime).available:
        pytest.skip("requires lavapipe")
    if not (
        lowering.can_lower("rust")
        and lowering.can_lower("glsl")
        and validators.available("spirv")
    ):
        pytest.skip("requires rust-gpu, glslang and SPIR-V tools")
    jobs = [
        (_feature(biased), direction, "rust")
        for biased in (False, True)
        for direction in ("input", "output")
    ]
    rows = runner.run(jobs, workers=1)
    assert len(rows) == len(jobs)
    for row, (feature, direction, _) in zip(rows, jobs):
        assert execution.executable(row) and row.direction == direction
        assert row.sources[0] == probes.build(feature, "rust").source
        assert row.companion_sources[0] == sampling.gradient(probes.DIALECTS, feature)
        for source in (row.sources[0], row.companion_sources[0]):
            assert f"u0{feature.spelling}(" in source
    checked, used = execution.run(rows, runtime.id, workers=1)
    assert len(checked) == len(rows) and used == [runtime.id]
    assert all(
        row.outcome == "supported" and row.runtime == runtime.id for row in checked
    )
    cleared, used = execution.run(checked, "none")
    assert not used and all(not row.runtime and row.unrun for row in cleared)
