"""Rust election probes compare the first active lane using a live storage input."""

from dataclasses import replace

from tools.coverage import execution, lanes, probes, runner
from tools.coverage.features import rust
from tools.coverage.model import Result, Signature, Type


def _elect():
    return rust._feature(
        "subgroup_elect",
        "arch",
        Signature(Type("bool"), ()),
        "",
        "",
        "compute",
        frozenset(),
    )


def test_election_keeps_the_whole_workgroup_and_divergent_control_flow():
    feature = _elect()
    assert lanes.cooperative(feature) and lanes.divergent(feature)
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    assert native.reads == crossgl.reads == ("int", f"-> {Type('int')!r}")
    assert f"compute(threads({execution.THREADS}))" in native.source
    assert f"local_size_x = {execution.THREADS}" in crossgl.source
    for probe, call, guard in (
        (native, "subgroup_elect()", f"if i % {lanes.SKIPPED} != 0"),
        (crossgl, "WaveIsFirstLane()", f"if (i % {lanes.SKIPPED}u != 0u)"),
    ):
        source = probe.source
        assert (
            source.index(guard)
            < source.index("iin[i +")
            < source.index(call)
            < source.index("outp[i] = word ^")
        )
        assert source.count("outp[i]") == 1
        baseline = probes.build(feature, probe.language, baseline=True)
        assert baseline.reads == probe.reads
        assert baseline.source == source.replace(call, "word == 0")


def test_election_compares_both_translations_and_requires_the_input():
    feature = _elect()
    native = probes.build(feature, "rust").source
    imported = runner.translate(native, ".rs", "cgl", "rust")
    for direction, source in (
        ("input", imported),
        ("output", probes.build(feature, "crossgl").source),
    ):
        translated = runner.translate(source, ".cgl", "rust", "cgl")
        result = Result(feature, direction, "supported", sources=(native, translated))
        assert execution.executable(result)
        assert f"compute(threads({execution.THREADS}, 1, 1))" in translated
        assert translated.index(f"i % {lanes.SKIPPED}") < translated.index(
            "subgroup_elect()"
        )
        assert "word ^ (if elected { 1 } else { 0 })" in translated
        assert not execution.executable(
            replace(result, sources=(native, translated.replace("iin", "other")))
        )
