"""Read bounded storage texels and compare the RGBA values written by Rust image probes."""

from dataclasses import replace
from pathlib import Path

import pytest

from tools.coverage import execution, lanes, probes, runner
from tools.coverage.features import spirv_std
from tools.coverage.model import Param, Result, Type

_TEXEL = Type("float", (4,))


@pytest.fixture(scope="module")
def features():
    source = Path(__file__).with_name("fixtures") / "spirv_std_image.rs"
    return {f.name: f for f in spirv_std.images(source.read_text(encoding="utf-8"))}


def test_storage_read_addresses_the_base_level_without_a_lod(features):
    feature = features["Image::read"]
    assert not lanes.cooperative(feature)
    for language, call, suffix in (
        ("rust", "u0.read(a1)", ""),
        ("crossgl", "imageLoad(u0, a1)", "u"),
    ):
        probe = probes.build(feature, language)
        baseline = probes.build(feature, language, baseline=True)
        assert probe.reads == baseline.reads == ("int", "int", f"-> {_TEXEL!r}")
        assert call in probe.source and call not in baseline.source
        for axis in range(2):
            address = f"iin[i + {axis}{suffix}] & 3"
            assert address in probe.source and address in baseline.source


def test_one_writer_per_texel_and_a_uniform_barrier_before_every_read(features):
    feature = features["Image::write"]
    assert lanes.cooperative(feature) and not lanes.divergent(feature)
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    assert f"compute(threads({execution.THREADS}))" in native.source
    assert f"local_size_x = {execution.THREADS}" in crossgl.source
    assert (
        native.reads
        == crossgl.reads
        == ("int", "int", *("float",) * 4, f"-> {_TEXEL!r}")
    )
    for probe, guard, write, barrier, read in (
        (
            native,
            "if i < 16",
            "u0.write(",
            "all_memory_barrier_with_group_sync()",
            "u0.read(",
        ),
        (
            crossgl,
            "if (i < 16u)",
            "imageStore(",
            "AllMemoryBarrierWithGroupSync()",
            "imageLoad(",
        ),
    ):
        before, after = probe.source.split(barrier)
        assert before.count(guard) == before.count(write) == 1
        assert before.index(guard) < before.index(write)
        assert "lane & 3, (lane / 4) & 3" in before
        assert before.rstrip().endswith("}")
        assert "if " not in after and f"outp[i] = {read}" in after
        assert "(lane + iin[0]) & 3, (lane / 4 + iin[1]) & 3" in after
        baseline = probes.build(feature, probe.language, baseline=True)
        assert baseline.reads == probe.reads
        assert write not in baseline.source and barrier in baseline.source
        assert read in baseline.source and " + rgba;" in baseline.source


@pytest.mark.parametrize("method", ["read", "write"])
def test_storage_image_probes_keep_their_live_storage_in_both_directions(
    features, method
):
    feature = features[f"Image::{method}"]
    native = probes.build(feature, "rust")
    imported = runner.translate(native.source, ".rs", "cgl", "rust")
    crossgl = probes.build(feature, "crossgl")
    for direction, source in (("input", imported), ("output", crossgl.source)):
        translated = runner.translate(source, ".cgl", "rust", "cgl")
        result = Result(
            feature, direction, "supported", sources=(native.source, translated)
        )
        assert execution.executable(result)
        assert "outp: &mut [Vec4]" in translated
        assert "u0.read(" in translated
        if method == "write":
            assert (
                translated.index("u0.write(")
                < translated.index("barrier_with_group_sync")
                < translated.index("u0.read(")
            )


def test_unrelated_storage_writes_keep_their_calling_convention(features):
    write = features["Image::write"]
    other = replace(
        write.signature, params=(*write.signature.params[:2], Param(Type("float")))
    )
    for changed in (
        replace(write, language="wgsl"),
        replace(write, stage="fragment"),
        replace(write, signature=other),
        replace(write, counterpart=other),
    ):
        assert not lanes.cooperative(changed)
