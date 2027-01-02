"""Group-wave queries must expose a measured partition of more than one wave."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner as harness
from tools.coverage import (
    executed,
    execution,
    hlsl_waves,
    lanes,
    lowering,
    probes,
    runner,
    validators,
)
from tools.coverage.model import Result

DEVICE = "vulkan-lavapipe"
COUNT, INDEX = hlsl_waves.QUERIES


@pytest.mark.parametrize("feature", hlsl_waves.QUERIES)
def test_only_direct_preview_queries_use_the_whole_group(feature):
    result = Result(feature, "input", "supported")
    assert hlsl_waves.accepts(result, DEVICE)
    assert not hlsl_waves.accepts(result, "d3d12-warp")
    assert not hlsl_waves.accepts(replace(result, into="hlsl"), DEVICE)
    assert not hlsl_waves.accepts(replace(result, direction="pair"), DEVICE)
    assert not lanes.divergent(feature)
    assert lanes.cooperative(feature)
    for change in ({"target": ""}, {"stage": "fragment"}, {"name": "DebugBreak"}):
        other = replace(feature, **change)
        assert not lanes.cooperative(other)
        assert not hlsl_waves.accepts(replace(result, feature=other), DEVICE)
    original = probes.build(feature, "hlsl").source
    assert "[numthreads(64, 1, 1)]" in original
    assert f"uint r = {feature.name}();" in original
    assert "if (" not in original


def test_preview_must_be_installed_and_part_of_the_execution_key(monkeypatch, tmp_path):
    called = []

    def command(name):
        called.append(name)
        return () if name == "dxc-preview" else (name,)

    monkeypatch.setattr(validators, "command", command)
    assert lowering.lower("hlsl", "unused", hlsl_target=COUNT.target) == (
        "",
        "dxc-preview is not installed",
    )
    assert called == ["dxc-preview"]

    versions = {"dxc-preview": "A", "dxc": "release"}
    monkeypatch.setattr(validators, "version", lambda name: versions.get(name, ""))
    monkeypatch.setattr(executed, "code_digest", lambda: "code")
    cache = executed.Kept(tmp_path, DEVICE, "device")
    item = Result(COUNT, "output", "supported")
    try:
        executed._compilers.cache_clear()
        cache.store(item, ("hlsl",), replace(item, runtime=DEVICE))
        assert cache.lookup(item, ("hlsl",)).runtime == DEVICE
        for tool in ("dxc-preview", "dxc"):
            old = versions[tool]
            versions[tool] = "different"
            executed._compilers.cache_clear()
            assert cache.lookup(item, ("hlsl",)) is None
            versions[tool] = old
    finally:
        executed._compilers.cache_clear()


def test_two_interleaved_waves_with_partial_activity_and_invalid_receipts():
    sentinel = execution._UNWRITTEN

    def words(*active):
        return np.array([*active, *([sentinel] * 5)], np.uint32)

    # A group of five split into three and two lanes of two four-lane waves.
    layout = words(0x40000, 0x40001, 0x40100, 0x40101, 0x40200)
    roles = {
        role: {
            "runtime": DEVICE,
            "case": f"00000-{role}",
            "outcome": "preserved",
            "numericalMatch": True,
            "inputUnchanged": True,
            "outputGuardIntact": True,
            "execution": {"device": "A", "runtime": DEVICE, "status": "executed"},
        }
        for role in ("native", "translated", "layout")
    }

    def verified(feature, values, partition=layout):
        captured = {
            "00000-layout": partition,
            "00000-native": values,
            "00000-translated": values,
        }
        return hlsl_waves.verified(feature.name, 0, roles, captured, 5, 2, sentinel)

    ids = words(1, 0, 1, 0, 1)
    assert verified(COUNT, words(2, 2, 2, 2, 2))
    assert verified(INDEX, ids)
    assert not verified(COUNT, ids)
    assert not verified(INDEX, words(0, 0, 0, 0, 0))
    assert not verified(INDEX, words(0, 0, 1, 1, 1))
    assert not verified(INDEX, words(2, 1, 2, 1, 2))
    assert not verified(INDEX, ids[:-1])
    assert not verified(INDEX, ids, layout.astype(np.float32))
    assert not verified(INDEX, ids, None)
    for i, value in [
        (0, 0x40001),
        (0, 0x30000),
        (1, 0x80001),
        (2, 0x40000),
        (3, 0x40401),
        (5, 0),
    ]:
        corrupt = layout.copy()
        corrupt[i] = value
        assert not verified(INDEX, ids, corrupt)
    assert not verified(INDEX, ids, words(*(0x80000 + 256 * i for i in range(5))))
    for record in roles.values():
        record["execution"]["device"] = "B"
        assert not verified(INDEX, ids)
        record["execution"]["device"] = "A"
        for field in ("case", "inputUnchanged", "outputGuardIntact", "numericalMatch"):
            previous = record.pop(field)
            assert not verified(INDEX, ids)
            record[field] = previous
    roles["layout"]["outcome"] = "driver-rejected"
    assert not verified(INDEX, ids)


def test_group_waves_match_native_and_detect_constant_translations(
    monkeypatch, tmp_path
):
    if not (
        validators.available("spirv")
        and lowering.can_lower("hlsl")
        and validators.available("hlsl", COUNT.target)
    ):
        pytest.skip("requires release DXC, the 6.10 preview and SPIR-V tools")
    selection = harness.select_runtimes(DEVICE, ["spirv"])
    if not selection["spirv"][0][1].available:
        pytest.skip("requires lavapipe")
    for key in (runner.VERDICTS, executed.EXECUTIONS):
        monkeypatch.delenv(key, raising=False)
    jobs = [
        (feature, side, "hlsl")
        for feature in hlsl_waves.QUERIES
        for side in ("input", "output")
    ]
    rows = runner.run(jobs, workers=1)
    cases = []
    for result in rows:
        assert result.outcome == "supported" and result.validator == "dxc"
        native, translated = result.sources
        assert native == probes.build(result.feature, "hlsl").source
        assert "[numthreads(64, 1, 1)]" in translated
        call = result.feature.name + "()"
        assert call in translated
        literal = "1u" if result.feature == COUNT else "0u"
        altered = translated.replace(call, literal)
        assert validators.validate(
            "hlsl", altered, target=result.feature.target
        ).accepted
        cases.extend((result, replace(result, sources=(native, altered))))
        if result.direction == "input":
            broken = native.replace(call, literal)
            cases.append(replace(result, sources=(broken, altered)))
    checked, used = execution.run(cases, DEVICE, workers=1)
    assert used == [DEVICE]
    for offset in (0, 5):
        good, wrong, bad, output, changed = checked[offset : offset + 5]
        for original in (good, output):
            assert (
                original.outcome == "supported" and original.runtime == DEVICE
            ), original.unrun
        for mutation in (wrong, changed):
            assert mutation.outcome == "wrong" and mutation.runtime == DEVICE
            assert (
                "dxc-preview" in mutation.detail
                and execution.DIVERGED in mutation.detail
            )
        assert bad.outcome == "supported" and not bad.runtime
        assert "multi-wave" in bad.unrun

    _check_short_groups(selection, tmp_path)


def _check_short_groups(selection, root):
    """Preserve the original singleton probe and a group with a partial final wave."""
    cases, outputs = [], {}
    for size in (1, 63):
        for feature in (COUNT, INDEX):
            source = probes.build(feature, "hlsl").source.replace(
                "numthreads(64,", f"numthreads({size},"
            )
            module = execution.as_spirv("hlsl", source, hlsl_target=feature.target)
            assert f"LocalSize {size} 1 1" in module
            identity = f"{size}-{feature.name}"
            path = root / (identity + ".spvasm")
            path.write_text(module)
            case = execution._case(
                identity, path, "spirv", (execution.inputs("fin"),), None, outputs, size
            )
            cases.append(replace(case, threads=64 if size == 1 else 63))
    records = harness.run_suite(
        cases, ["spirv"], ["strict"], selection, root, reference=True
    )
    assert len(records) == 4 and all(
        record["outcome"] == "preserved" for record in records
    )
    for size, active in ((1, 64), (63, 63)):
        count, ids = (outputs[f"{size}-{feature.name}"] for feature in (COUNT, INDEX))
        for values in (count, ids):
            assert np.all(values[active:] == execution._UNWRITTEN)
        groups = int(count[0])
        assert groups == 1 if size == 1 else 1 < groups <= active
        assert np.all(count[:active] == groups)
        assert set(ids[:active]) == set(range(groups))
