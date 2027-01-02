"""An original fragment and its varying companion must both read the right texture."""

import os
import re
import struct
from dataclasses import replace

import pytest

from tests.conformance import native, runtimes
from tools.coverage import (
    execution,
    lowering,
    probes,
    runner,
    rustgpu,
    validators,
    vulkan_draws,
)
from tools.coverage import vulkan_sampling as sampling
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type

_RUNTIME = runtimes.RUNTIMES["vulkan-lavapipe"]


def _feature(combined=False):
    image = "Image!(2D, type=f32, sampled)"
    color = Type("float", (4,))
    xy = Param(Type("float", (2,)))
    arguments = (
        (Param(Type.other(f"SampledImage<{image}>")), xy)
        if combined
        else (Param(Type.other(image)), Param(Type.other("Sampler")), xy)
    )
    return Feature(
        "rust",
        "function",
        "SampledImage::sample" if combined else "Image::sample",
        Signature(color, arguments),
        stage="fragment",
        group="image",
        spelling=".sample",
        crossgl="texture",
        counterpart=Signature(color, (Param(Type.other("sampler2D")), xy)),
    )


@pytest.mark.parametrize("combined", [False, True])
def test_requires_both_original_checks_and_the_exact_sampling_profile(combined):
    feature = _feature(combined)
    assert sampling.supports(feature) and not vulkan_draws.supports(feature)
    assert not sampling.supports(replace(feature, stage="compute"))
    assert not sampling.supports(replace(feature, name="Image::sample_bias"))
    assert not sampling.supports(
        replace(feature, signature=_feature(not combined).signature)
    )
    profiled = replace(feature, target=rustgpu.FRAGMENT_CORE)
    row = Result(
        profiled, "input", "supported", sources=("a", "b"), companion_sources=("c", "d")
    )
    assert execution.executable(row)
    assert not execution.executable(replace(row, reference="rust"))
    assert not execution.executable(replace(row, direction=PAIR, into="glsl"))
    assert not execution.executable(replace(row, feature=feature))
    assert not execution.executable(
        replace(row, feature=replace(feature, target=rustgpu.OPTIMIZED))
    )
    assert not execution.executable(replace(row, outcome="untested"))
    assert "texture(u0, coord)" in sampling.gradient(
        probes.DIALECTS, feature, crossgl=True
    )
    assert (
        "u0.sample(coord)" if combined else "u0.sample(*u1, coord)"
    ) in sampling.gradient(probes.DIALECTS, feature)


def test_changed_profile_and_missing_sources_clear_a_previous_draw():
    feature = replace(_feature(), target=rustgpu.FRAGMENT_CORE)
    row = Result(
        feature,
        "input",
        "supported",
        sources=("a", "b"),
        companion_sources=("c", "d"),
        runtime=_RUNTIME.id,
    )
    replay = [
        replace(row, sources=()),
        replace(row, feature=replace(feature, target="")),
        replace(row, feature=replace(feature, name="Image::sample_bias")),
    ]
    assert not any(execution.executable(r) for r in replay)
    cleared, used = execution.run(replay, "none")
    assert not used and all(not r.runtime and r.unrun for r in cleared)


@pytest.mark.parametrize("accepted", [(None, True), (False, True), (True, False)])
def test_device_profile_cannot_replace_an_ordinary_compiler_check(accepted):
    row = Result(_feature(), "output", "supported")
    original, generated = accepted
    result = runner._with_sources(
        row,
        "native",
        "target",
        validators.Verdict(original, "") if original is not None else None,
        validators.Verdict(generated, ""),
    )
    assert not result.sources and not result.rust_profile
    assert "original Rust compiler checks" in result.unrun


@pytest.mark.parametrize("rejected", ["source", "target"])
def test_failed_device_profile_cannot_supply_a_draw(monkeypatch, rejected):
    row = Result(_feature(), "input", "supported")
    calls = []

    def check(language, source, stage, entry, profile):
        assert (language, stage, profile) == ("rust", "fragment", rustgpu.FRAGMENT_CORE)
        calls.append(source)
        return validators.Verdict(source != rejected, "profile rejected")

    monkeypatch.setattr(runner, "_validated", check)
    result = runner._sample_sources(row, "source", "target")
    assert calls == (["source"] if rejected == "source" else ["source", "target"])
    assert not execution.executable(result) and not result.sources
    assert not result.rust_profile and "profile rejected" in result.unrun


@pytest.mark.parametrize("route", ["texture", "shadow", "projected-shadow"])
def test_single_writer_draw_uses_both_storage_files_and_the_texture_manifest(
    tmp_path, monkeypatch, route
):
    def capture(job, args):
        assert args[1:5] == [f"--draw-{route}", "vertex.spv", "shader.spv", "probe"]
        assert args[6:] == [
            f"0:inout:{tmp_path / 'input.bin'}",
            f"1:inout:{tmp_path / 'output.bin'}",
            f"res:{tmp_path / 'resources.txt'}",
            "--vulkan-memory-model",
        ]
        args[5].write_bytes(bytes(256))
        return {"device": "test"}

    monkeypatch.setattr(native, "_run_vulkan", capture)
    job = dict(
        directory=str(tmp_path),
        colors=1,
        route=route,
        vertex="vertex.spv",
        binary="shader.spv",
        entry="probe",
        vulkan_memory_model=True,
    )
    assert native.execute_vulkan_draw(job)["device"] == "test"
    for incompatible in (
        dict(colors=2),
        dict(point=True),
        dict(depth=True),
        dict(sample_reader="extract.spv"),
        dict(geometry_shader=True),
        dict(vulkan_memory_model=False),
    ):
        with pytest.raises(ValueError):
            native.execute_vulkan_draw({**job, **incompatible})


def _results(directory):
    jobs, results = [], {}
    assert sampling._DRAWS == ((0, None, None, False), (2, None, None, False))
    for level, draw in enumerate(sampling._DRAWS):
        for frame in sampling._FRAMES:
            path = directory / str(len(jobs)) / "execute.json"
            path.parent.mkdir()
            jobs.append((draw, frame, path))
            results[path] = dict(
                status="executed",
                runtime=_RUNTIME.id,
                device=_RUNTIME.expect,
                api="1.3",
            )
            # The two coordinate pairs land at (3,0), (1,3) on level
            # zero and at (0,1), (1,1) on level one after the UV shift.
            seed = frame[2]
            index = (3, 13, 13, 2, 3, 3)[len(jobs) - 1]
            values = [
                ((28 * index + 7 * i + 29 * seed + 5 * level) % 61) / 8 + 0.0625
                for i in range(4)
            ]
            (path.parent / "input.bin").write_bytes(sampling._coordinates(frame, draw))
            (path.parent / "pixels.bin").write_bytes(
                bytes(16) + struct.pack("<4f", -11, -12, -13, -14) * 15
            )
            (path.parent / "output.bin").write_bytes(
                struct.pack("<4f", *values) + sampling._GUARD
            )
    return jobs, results


def test_distinct_texels_and_complete_replies_required(tmp_path):
    jobs, results = _results(tmp_path)
    assert len({(path.parent / "output.bin").read_bytes() for _, _, path in jobs}) == 6
    words, record = sampling._readback(_RUNTIME, jobs, results)
    assert record["outcome"] == "preserved" and len(words) == 6 * (36 + 36 + 64)
    missing = jobs[-1][-1]
    for incomplete in (
        jobs[:-1],
        [*jobs[:-1], jobs[0]],
        [*jobs[:-1], (*jobs[-1][:2], jobs[0][-1])],
        [*jobs[:-1], (*jobs[-1][:2], jobs[0][-1].with_name("another.json"))],
    ):
        assert sampling._readback(_RUNTIME, incomplete, results)[0] is None
    for change in (
        dict(runtime="other"),
        dict(api="1.2"),
        dict(device=""),
        dict(status="timeout"),
        dict(status="preserved"),
        dict(status="diverged"),
        dict(api=None),
        dict(device=None),
    ):
        records = {**results, missing: {**results[missing], **change}}
        words, record = sampling._readback(_RUNTIME, jobs, records)
        assert words is None and record["outcome"] in ("timeout", "unavailable")
    del results[missing]
    assert sampling._readback(_RUNTIME, jobs, results)[0] is None


@pytest.mark.parametrize(
    "name,word",
    [
        ("input.bin", 1),
        ("input.bin", 35),
        ("output.bin", 0),
        ("output.bin", 35),
        ("pixels.bin", 0),
        ("pixels.bin", 63),
    ],
)
def test_checks_every_readback_and_preserves_incomplete_evidence(tmp_path, name, word):
    jobs, results = _results(tmp_path)
    file = jobs[-1][-1].parent / name
    data = bytearray(file.read_bytes())
    data[word * 4] ^= 1
    file.write_bytes(data)
    words, record = sampling._readback(_RUNTIME, jobs, results)
    assert words is None
    if name == "input.bin":
        assert (
            record["outcome"] == "memory-corruption"
            and record["inputUnchanged"] is False
        )
    elif name == "output.bin" and word >= 4:
        assert (
            record["outcome"] == "memory-corruption"
            and record["outputGuardIntact"] is False
        )
    else:
        assert record["outcome"] == "diverged" and record["numericalMatch"] is False
    assert f"{name} word {word}" in record["message"]
    assert (
        f"observed 0x{struct.unpack_from('<I', data, word * 4)[0]:08x}" in record[
            "message"
        ]
    )
    file.write_bytes(data[:-4])
    assert sampling._readback(_RUNTIME, jobs, results)[1]["outcome"] == "unavailable"


def test_later_guard_damage_takes_priority_over_an_earlier_wrong_color(tmp_path):
    jobs, results = _results(tmp_path)
    for index in (0, -1):
        path = jobs[index][-1].parent / "output.bin"
        data = bytearray(path.read_bytes())
        data[0] ^= 1
        if index == -1:
            data[16] ^= 1
        path.write_bytes(data)
    words, record = sampling._readback(_RUNTIME, jobs, results)
    assert words is None and record["outcome"] == "memory-corruption"
    assert record["outputGuardIntact"] is False and "word 4" in record["message"]


def _swapped(program, pattern=r"fin\[[^]]+\]"):
    first, second = re.findall(pattern, program)
    return (
        program.replace(first, "FIRST").replace(second, first).replace("FIRST", second)
    )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_compare_the_original_and_gradient_programs_on_lavapipe():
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
            (_feature(combined), direction, "rust")
            for combined in (False, True)
            for direction in ("input", "output")
        ],
        workers=1,
    )
    assert len(rows) == 4 and all(execution.executable(row) for row in rows)
    row = rows[0]
    native_source, translated = row.sources
    first, second = row.companion_sources
    swapped_uv = _swapped(second, r"uv\.[xy]")
    assert second != swapped_uv
    missing = replace(row, companion_sources=())
    cases = [
        replace(row, sources=(native_source, _swapped(translated))),
        replace(row, companion_sources=(first, _swapped(second))),
        replace(row, companion_sources=(first, swapped_uv)),
        replace(row, sources=(_swapped(native_source), _swapped(translated))),
        missing,
    ]
    checked, used = execution.run([*rows, *cases], _RUNTIME.id, workers=1)
    assert used == [_RUNTIME.id]
    assert all(
        item.outcome == "supported" and item.runtime == _RUNTIME.id
        for item in checked[:4]
    )
    assert len(checked) == len(rows) + len(cases)
    for level, wrong in zip((0, 1, 1), checked[4:7]):
        assert (
            wrong.outcome == "wrong"
            and execution.failure(wrong.detail) == execution.DIVERGED
        )
        assert f"Mip {level}" in wrong.detail
    assert not checked[7].runtime and "its native probe diverged" in checked[7].unrun
    assert not checked[8].runtime and checked[8].unrun
    cleared, used = execution.run(checked[:4], "none")
    assert not used and all(
        not row.runtime and row.unrun == vulkan_draws.NOT_SELECTED for row in cleared
    )
