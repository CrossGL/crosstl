"""Group barriers exchange storage and shared words between live Rust invocations."""

from dataclasses import replace

import pytest

from tools.coverage import execution, lanes, probes, runner
from tools.coverage.features import rust
from tools.coverage.model import VOID, Param, Result, Signature, Type


def _barrier(name):
    return rust._feature(
        name, "arch", Signature(VOID, ()), "", "", "compute", frozenset({"barrier"})
    )


@pytest.mark.parametrize(
    "kind,call,words",
    [
        ("workgroup", "barrier()", 1),
        ("device", "DeviceMemoryBarrierWithGroupSync()", 2),
        ("all", "AllMemoryBarrierWithGroupSync()", 3),
    ],
)
def test_group_sync_exchanges_words_in_the_correct_memory(kind, call, words):
    feature = _barrier(f"{kind}_memory_barrier_with_group_sync")
    assert lanes.cooperative(feature) and not lanes.divergent(feature)
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    count = execution.THREADS
    assert (
        native.reads == crossgl.reads == ("uint",) + (f"-> {Type('uint')!r}",) * words
    )
    assert f"compute(threads({count}))" in native.source
    assert f"local_size_x = {count}" in crossgl.source
    for probe, barrier, suffix in (
        (native, feature.name + "()", ""),
        (crossgl, call, "u"),
    ):
        source = probe.source
        assert "if " not in source and source.count(barrier) == 1
        peer = f"(i + {count//2}{suffix}) % {count}{suffix}"
        own = f"(i + {count}{suffix}) % {count}{suffix}"
        publish, read = source.split(barrier)
        assert "uin[i +" in publish
        assert ("tile[i] = value ^" in publish) == (kind != "device")
        assert ("outp[i] = value;" in publish) == (kind != "workgroup")
        assert (f"tile[{peer}]" in read) == (kind != "device")
        assert (f"outp[{peer}]" in read) == (kind != "workgroup")
        assert source.count("outp[") - source.count("= outp[") == words
        baseline = probes.build(feature, probe.language, baseline=True)
        assert baseline.reads == probe.reads
        assert barrier not in baseline.source and peer not in baseline.source
        assert baseline.source.count(own) == source.count(peer)

    imported = runner.translate(native.source, ".rs", "cgl", "rust")
    for direction, source in (("input", imported), ("output", crossgl.source)):
        translated = runner.translate(source, ".cgl", "rust", "cgl")
        result = Result(
            feature, direction, "supported", sources=(native.source, translated)
        )
        assert execution.executable(result)
        assert f"compute(threads({count}, 1, 1))" in translated
        assert ("#[spirv(workgroup)]" in translated) == (kind != "device")
        assert (
            translated.index("uin[")
            < translated.index("barrier")
            < translated.index(f"+ {count//2}) % {count}")
        )


def test_memory_fences_and_other_barrier_signatures_do_not_exchange_words():
    group = _barrier("workgroup_memory_barrier_with_group_sync")
    for other in (
        _barrier("workgroup_memory_barrier"),
        _barrier("device_memory_barrier"),
        _barrier("all_memory_barrier"),
        _barrier("subgroup_barrier"),
        replace(group, language="hlsl"),
        replace(group, stage="fragment"),
        replace(group, signature=Signature(VOID, (Param(Type("uint")),))),
    ):
        assert not lanes.cooperative(other)
        assert not lanes.rust_group_barrier(other)
