"""Require both the original shared computation and a synchronized peer read."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, gles_from_opencl, gles_opencl_exchange
from tools.coverage import gles_opencl_shared as exchanges
from tools.coverage import gles_shared, pairs, probes, runner
from tools.coverage.model import DirectCompute, Feature, Result

ROUTES = (("opencl", "gles"), ("gles", "opencl"))


def _features(source, target):
    for name, group in exchanges.GROUPS.items():
        feature = Feature(source, "compute", name, None, group=group)
        yield feature, replace(feature, language=target)


@pytest.mark.parametrize("source,target", ROUTES)
def test_shared_reference_needs_the_exact_template_and_two_distinct_lanes(
    source, target
):
    import numpy as np

    assert set(exchanges.GROUPS) == gles_shared.PROBES
    host = execution.DIRECT_PAIRS[source, target]
    for feature, partner in _features(source, target):
        assert host.matches(feature, partner)
        assert not host.matches(feature, replace(partner, group="OpControlBarrier"))
        assert not host.matches(feature, replace(partner, stage="fragment"))
        native = probes.build(feature, source).source
        row = Result(
            feature,
            "pair",
            "supported",
            sources=(native, "other"),
            into=target,
            direct=DirectCompute(feature, native),
        )
        assert host.accepts(row)
        assert not host.accepts(
            replace(row, sources=(native.replace("barrier(", "abs("), "other"))
        )
        name = feature.name
        two = gles_opencl_exchange.companion(name, probes.DIALECTS[source])
        assert exchanges.safe(two, name, source, True, two, native=True)
        assert not exchanges.safe(two, name, source, True, None, native=True)
        for bad in (
            two.replace("lane ^ 1u", "lane ^ 0u"),
            two.replace("barrier(", "abs("),
            native,
        ):
            assert not exchanges.safe(bad, name, source, True, two, native=True)
        for wide in (False, True):
            data, expected = exchanges.samples(name, wide)
            assert len(data) == len(expected) == 64
            if wide:
                assert np.all(expected[::2] != expected[1::2])
            words = expected.tolist()

            def valid():
                if source == "opencl":
                    return gles_from_opencl._expected(feature, words, wide=wide)
                return not host._unverified(
                    row, {"version": "ES", "words": words}, wide=wide
                )

            assert valid()
            for i in range(64):
                words[i] ^= 1
                assert not valid()
                words[i] ^= 1


def _altered(row):
    native, target = row.sources
    es = row.into == "gles"
    out = "outp[i]" if es else "b1[i]"
    inp = exchanges.input_name(row.feature.name, False) if es else "b0"
    zero = "0.0" if row.feature.name == "shared-memory" else "0"
    store = next(line for line in target.splitlines() if out + " =" in line)
    barrier = next(line for line in target.splitlines() if "barrier(" in line)
    for text in (
        target.replace(store, ""),
        target.replace(out, out.replace("i", "i + 1u")),
        target.replace(store, store + f"\n    {inp}[i] = {zero};"),
        target.replace(barrier, "", 1),
    ):
        assert text != target
        yield replace(row, sources=(native, text))


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL and llvmpipe"
)
def test_both_shared_launches_with_live_guard_and_wrong_peer_controls(monkeypatch):
    rows = []
    companions = {}
    # Batch the positive and negative launches on the same workers. The
    # second translation alone reads its own lane. Both originals must pass.
    seen = set()
    translate = runner.translate

    def own_lane(source, *args, **kwargs):
        text = translate(source, *args, **kwargs)
        if source not in companions:
            return text
        name, language = companions[source]
        template = gles_opencl_exchange.companion(name, probes.DIALECTS[language])
        if source in seen:
            changed = text.replace("lane ^ 1u", "lane ^ 0u")
            assert changed != text
            return changed
        seen.add(source)
        assert exchanges.safe(text, name, language, True, template)
        unsafe_schedules = [
            text.replace("lane ^ 1u", "lane ^ 2u"),
            text.replace("[lane]", "[0]").replace("int(lane))]", "int(0))]"),
            text.replace("barrier(", "missing("),
            text.replace("[other]", "[2]"),
            text.replace("local_size_x = 2", "local_size_x = 1").replace(
                "reqd_work_group_size(2", "reqd_work_group_size(1"
            ),
        ]
        if name == "barrier-in-loop":
            # This barrier protects the next iteration's writes.
            before, found, after = text.rpartition("barrier(")
            assert found
            unsafe_schedules.append(before + "missing(" + after)
        if language == "opencl":
            unsafe_schedules.append(text.replace("CLK_LOCAL_MEM_FENCE | ", ""))
        elif name == "shared-memory-in-helper":
            unsafe_schedules.append(text.replace(", int(0));", ", int(1));"))
        for unsafe in unsafe_schedules:
            assert unsafe != text
            assert not exchanges.safe(unsafe, name, language, True, template)
        return text

    monkeypatch.setattr(runner, "translate", own_lane)
    for source, target in ROUTES:
        for feature, partner in _features(source, target):
            program = gles_opencl_exchange.companion(
                feature.name, probes.DIALECTS[source]
            )
            companions[program] = feature.name, target
            row = pairs.run_pair(feature, source, target, partner)
            assert execution.executable(row), row
            wrong = pairs._direct_compute(row, probes.build(feature, source))
            assert (
                wrong.direct.companion
                and wrong.direct.companion != row.direct.companion
            )
            rows.extend((row, wrong, *_altered(row)))
    devices = gles_from_opencl.DEVICES
    results, used = execution.run(rows, ",".join(devices))
    assert set(used) == set(devices)
    assert len(results) == 12 * 6
    assert len(seen) == 12
    for i in range(0, len(results), 6):
        ok, own, missing, shifted, clobber, unsafe = results[i : i + 6]
        assert (
            ok.runtime and ok.outcome == "supported" and ok.sources == rows[i].sources
        )
        for bad in (own, missing, shifted, clobber):
            assert bad.runtime == ok.runtime and bad.outcome == "wrong", bad
        assert "Word 0:" in own.detail and "two-lane exchange" in own.detail
        for bad in (shifted, clobber):
            assert execution._BROKEN["memory-corruption"] in bad.detail
        assert not unsafe.runtime and "unverified" in unsafe.unrun, unsafe
