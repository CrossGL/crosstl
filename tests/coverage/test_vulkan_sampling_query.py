"""Read both LOD components, including the device-specific limit at zero slope."""

import os
import struct
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, probes, runner, rustgpu, validators
from tools.coverage import vulkan_sampling as sampling
from tools.coverage.model import Feature, Param, Signature, Type

_RUNTIME = runtimes.RUNTIMES["vulkan-lavapipe"]


def _feature():
    uv = Type("float", (2,))
    inputs = (
        Param(Type.other("Image!(2D, type=f32, sampled)")),
        Param(Type.other("Sampler")),
        Param(uv),
    )
    return Feature(
        "rust",
        "function",
        "Image::query_lod",
        Signature(uv, inputs),
        group="image",
        stage="fragment",
        crossgl="textureQueryLod",
        spelling=".query_lod",
        counterpart=Signature(uv, (Param(Type.other("sampler2D")), Param(uv))),
    )


def test_only_the_two_component_query_uses_the_image_query_profile():
    feature = _feature()
    assert sampling.supports(feature)
    assert sampling.profile(feature.name) == rustgpu.FRAGMENT_QUERY
    assert sampling.profile("Image::sample") == rustgpu.FRAGMENT_CORE
    for invalid in (
        replace(feature, crossgl="texture"),
        replace(feature, spelling=".sample"),
        replace(feature, signature=Signature(Type("float"), feature.signature.params)),
        replace(feature, counterpart=feature.signature),
        replace(feature, stage="compute"),
        replace(feature, target=rustgpu.FRAGMENT_CORE),
    ):
        assert not sampling.supports(invalid)
        assert not sampling.supports(
            replace(invalid, target=invalid.target or rustgpu.FRAGMENT_QUERY), draw=True
        )
    native = sampling.gradient(probes.DIALECTS, feature)
    crossgl = sampling.gradient(probes.DIALECTS, feature, crossgl=True)
    assert "let r: Vec2 = u0.query_lod(*u1, coord);" in native
    assert "vec2 r = textureQueryLod(u0, coord);" in crossgl


def _results(root, low=-48):
    schedule = sampling._schedule(sampling._METHODS["Image::query_lod"])
    assert [draw.texels_per_pixel for draw in schedule] == [0, 0.5, 1, 2, 4]
    expected = [(0, low), (0, -1), (0, 0), (1, 1), (1, 2)]
    guard = struct.pack("<32I", *(0x7F000000 + i for i in range(32)))
    jobs, replies = [], {}
    for draw, pair in zip(schedule, expected):
        assert draw.frames == ((3, 0, 0), (-3, 7, 0), (-3, 7, 1))
        for i, frame in enumerate(draw.frames):
            directory = root / str(len(jobs))
            directory.mkdir()
            job = directory / "job.json"
            jobs.append((draw, frame, job))
            replies[job] = dict(
                status="executed",
                runtime=_RUNTIME.id,
                device=_RUNTIME.expect,
                api="1.3",
            )
            x, y = (0.875, 0.125) if i == 0 else (-0.625, 1.875)
            (directory / "input.bin").write_bytes(
                struct.pack("<4f", x, y, -81, 13) + guard
            )
            (directory / "output.bin").write_bytes(
                struct.pack("<2f", *pair) + b"\xa5" * 8 + guard
            )
            (directory / "pixels.bin").write_bytes(sampling._PIXELS)
    return jobs, replies


@pytest.mark.parametrize("low", [-1, 0, float("nan"), float("inf"), float("-inf")])
def test_uniform_reference_must_be_finite_and_lower_than_the_half_rate(tmp_path, low):
    jobs, replies = _results(tmp_path, low)
    assert sampling._query_reference(_RUNTIME, jobs, replies) is None


def test_every_reference_frame_must_pass_on_the_measured_device(tmp_path):
    jobs, replies = _results(tmp_path)
    reference = sampling._query_reference(_RUNTIME, jobs, replies)
    assert reference == ((_RUNTIME.expect, "1.3"), -48)
    assert sampling._query_reference(_RUNTIME, jobs[:-1], replies) is None

    def read(control):
        return sampling._readback(
            _RUNTIME, jobs, replies, schedule=sampling._LODS, reference=control
        )

    words, result = read(reference)
    assert result["outcome"] == "preserved" and len(words) == 15 * 136
    assert read(None)[1]["outcome"] == "unavailable"
    assert read((reference[0], -52))[1]["outcome"] == "diverged"
    for reply in replies.values():
        reply["api"] = "1.2"
    assert read(reference)[1]["outcome"] == "unavailable"
    replies[jobs[-1][2]]["api"] = "1.3"
    assert sampling._query_reference(_RUNTIME, jobs, replies) is None


@pytest.mark.parametrize("index,word", [(1, 1), (3, 0), (14, 1), (14, 2), (14, 35)])
def test_wrong_lod_or_overwrite_also_invalidates_the_reference(tmp_path, index, word):
    jobs, replies = _results(tmp_path)
    reference = sampling._query_reference(_RUNTIME, jobs, replies)
    path = jobs[index][2].parent / "output.bin"
    data = bytearray(path.read_bytes())
    data[word * 4] ^= 1
    path.write_bytes(data)
    assert sampling._query_reference(_RUNTIME, jobs, replies) is None
    words, record = sampling._readback(
        _RUNTIME, jobs, replies, schedule=sampling._LODS, reference=reference
    )
    assert words is None and f"output.bin word {word}" in record["message"]
    if word >= 2:
        assert record["outcome"] == "memory-corruption"
        assert record["outputGuardIntact"] is False
    else:
        assert record["outcome"] == "diverged" and record["numericalMatch"] is False


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_both_query_directions_on_lavapipe():
    if not runtimes.provision(_RUNTIME).available:
        pytest.skip("requires lavapipe")
    if not (
        lowering.can_lower("rust")
        and lowering.can_lower("glsl")
        and validators.available("spirv")
    ):
        pytest.skip("requires rust-gpu, glslang and SPIR-V tools")
    feature = _feature()
    rows = runner.run([(feature, d, "rust") for d in ("input", "output")], workers=1)
    assert len(rows) == 2
    for row in rows:
        assert row.feature.target == rustgpu.FRAGMENT_QUERY and execution.executable(
            row
        )
        assert row.sources[0] == probes.build(feature, "rust").source
        assert row.companion_sources[0] == sampling.gradient(probes.DIALECTS, feature)
    native, translated = rows[1].companion_sources
    swapped = (
        translated.replace("uv.x", "uv.T")
        .replace("uv.y", "uv.x")
        .replace("uv.T", "uv.y")
    )
    assert swapped != translated
    cases = [
        replace(rows[1], companion_sources=(native, swapped)),
        replace(rows[0], companion_sources=()),
    ]
    checked, used = execution.run([*rows, *cases], _RUNTIME.id, workers=1)
    assert used == [_RUNTIME.id] and len(checked) == 4
    assert all(
        r.outcome == "supported" and r.runtime == _RUNTIME.id for r in checked[:2]
    )
    assert all(not r.runtime and r.unrun for r in checked[2:])
    cleared, used = execution.run(checked[:2], "none")
    assert not used and all(not row.runtime and row.unrun for row in cleared)
