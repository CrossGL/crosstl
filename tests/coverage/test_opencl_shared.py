"""A single invocation cannot exercise a read from a peer in shared memory."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution, gles_opencl_exchange
from tools.coverage import gles_opencl_shared as shared
from tools.coverage import opencl_compute, probes, runner, validators
from tools.coverage.model import DirectCompute, Feature, Result


def _feature(name):
    return Feature("opencl", "compute", name, None, group=shared.GROUPS[name])


def test_only_the_checked_tile_and_barrier_schedule_can_run():
    f = _feature("barrier-in-loop")
    raw = probes.build(f, "opencl").source
    pair = gles_opencl_exchange.companion(f.name, probes.DIALECTS["opencl"])
    direct = DirectCompute(f, raw, (pair, pair), target_templates=(raw, pair))
    row = Result(
        f, "input", "supported", validator="clang", sources=(raw, raw), direct=direct
    )
    assert execution.executable(row)
    for bad in (
        replace(row, direct=None),
        replace(row, direct=replace(direct, companion=())),
        replace(row, direct=replace(direct, target_templates=())),
        replace(row, direct=replace(direct, target_templates=(raw,))),
        replace(row, direct=replace(direct, companion=(pair,))),
        replace(row, direct=replace(direct, target_templates=(pair, raw))),
        replace(row, direct=replace(direct, source=pair)),
        replace(row, direct=replace(direct, error="incomplete")),
        replace(row, sources=(pair, raw)),
        replace(row, sources=(raw, pair)),
        replace(row, direction="output"),
        replace(row, validator="dxc"),
        replace(row, validation_timeout="clang"),
        replace(row, partner_target="opencl"),
        replace(row, storage_offset=4),
        replace(row, feature=replace(f, category="resource")),
        replace(row, feature=replace(f, group="other")),
    ):
        assert not execution.executable(bad)
        (stale,), used = execution.run(
            [replace(bad, runtime=opencl_compute.RUNTIME)], opencl_compute.RUNTIME
        )
        assert not stale.runtime and not used

    # Check the loop's second barrier independently of the first.
    no_second = pair.replace("barrier(CLK_LOCAL_MEM_FENCE);\n    }", "}")
    assert no_second != pair and not execution.executable(
        replace(row, direct=replace(direct, companion=(pair, no_second)))
    )
    for old, new in (
        ("lane ^ 1u", "lane ^ 2u"),
        ("tile[lane]", "tile[other]"),
        ("iin[i]", "iin[i + 1u]"),
        ("CLK_LOCAL_MEM_FENCE", "CLK_GLOBAL_MEM_FENCE"),
        ("barrier(CLK_LOCAL_MEM_FENCE);", ""),
        ("size(2, 1, 1)", "size(1, 1, 1)"),
        ("float* outp", "int* outp"),
        ("probe(", "other("),
    ):
        changed = pair.replace(old, new, 1)
        assert changed != pair
        for programs in ((pair, changed), (changed, pair)):
            assert not execution.executable(
                replace(row, direct=replace(direct, companion=programs))
            )


@pytest.mark.parametrize("direction", ("input", "output"))
@pytest.mark.parametrize("failed", ("native", "target"))
def test_exchange_needs_both_compiler_checks(monkeypatch, direction, failed):
    f = _feature("shared-memory")
    raw = probes.build(f, "opencl").source
    pair = gles_opencl_exchange.companion(f.name, probes.DIALECTS["opencl"])
    row = Result(f, direction, "supported", validator="clang")

    def validate(language, source, stage, *args):
        return validators.Verdict(
            source != (pair if failed == "native" else "target"), "bad exchange"
        )

    monkeypatch.setattr(runner, "_validated", validate)
    monkeypatch.setattr(runner, "translate", lambda *a, **k: "target")
    monkeypatch.setattr(runner, "_checked_translation", lambda *a, **k: "target")
    ok = validators.Verdict(True)
    rejected = validators.Verdict(False, "bad original")
    for source, target in ((None, ok), (rejected, ok), (ok, rejected)):
        first = runner._with_sources(row, raw, raw, source, target)
        assert not first.direct and not execution.executable(first)
    checked = runner._with_sources(row, raw, raw, ok, ok)
    assert checked.sources == (raw, raw) and not execution.executable(checked)
    (missing,), used = execution.run([checked], opencl_compute.RUNTIME)
    assert not used and not missing.runtime
    assert (
        f"cannot verify two-lane exchange: {failed} compiler: bad exchange"
        in missing.unrun
    )
    (disabled,), used = execution.run([missing], "none")
    assert not used and not disabled.runtime and not disabled.unrun


@pytest.mark.parametrize("failed", range(4))
def test_incomplete_or_damaged_exchange_stays_distinct(monkeypatch, failed):
    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace())
    f = _feature("shared-memory")
    for short in (False, True):
        dispatched = []

        def dispatch(queue, source, inputs, initial, *args, grid=None):
            wide = source.endswith("pair")
            operand, expected = shared.samples(f.name, wide)
            assert len(inputs) == 1 and inputs[0].tobytes() == operand.tobytes()
            assert len(initial) == 72 and grid == (((64,), (2,)) if wide else None)
            dispatched.append(source)
            if failed == len(dispatched) - 1:
                if short:
                    return expected[:-1]
                expected[0] ^= 1
            return expected

        monkeypatch.setattr(opencl_compute, "_dispatch", dispatch)
        started = []
        verdict = opencl_compute._compare(
            None,
            f.name,
            f.group,
            ("native", "target"),
            lambda: started.append(True),
            companion=("native-pair", "target-pair"),
        )
        assert dispatched == ["native", "native-pair"] + (
            ["target", "target-pair"] if failed >= 2 else []
        )
        assert started == ([True] if failed >= 2 else [])
        if short:
            assert set(verdict) == {"unrun"}
        elif failed < 2:
            assert "native OpenCL shared-memory result differs" in verdict["unrun"]
        else:
            assert "1 output words differ" in verdict["wrong"]
        if not short:
            assert ("two-lane exchange" if failed % 2 else "1 by 1 workgroup") in next(
                iter(verdict.values())
            )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_checks_original_output_guards_and_exchange_in_both_directions():
    cases = []
    for name in shared.GROUPS:
        for build in runner.run_input, runner.run_output:
            row = build(_feature(name), "opencl")
            assert execution.executable(row) and row.direct
            source, target = row.sources
            pair, translated = row.direct.companion
            assert pair == gles_opencl_exchange.companion(
                name, probes.DIALECTS["opencl"]
            )
            # The first guard word is allocated. Verify an off-by-one store
            # on the original even when the companion matches.
            shifted = target.replace("outp[i]", "outp[i + 1u]")
            own = translated.replace("lane ^ 1u", "lane ^ 0u")
            native = pair.replace("lane ^ 1u", "lane ^ 0u")
            for old, new in ((target, shifted), (translated, own), (pair, native)):
                assert (
                    old != new
                    and validators.validate("opencl", new, "compute").accepted
                )
            cases.append(row)
            cases.append(replace(row, sources=(source, shifted)))
            cases.append(
                replace(row, direct=replace(row.direct, companion=(pair, own)))
            )
            # An identically damaged native shader cannot validate the target.
            cases.append(
                replace(
                    row,
                    direct=replace(
                        row.direct,
                        companion=(native, own),
                        target_templates=(source, native),
                    ),
                )
            )
    results, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert len(results) == len(cases) == 48 and used == [opencl_compute.RUNTIME]
    for i, (original, row) in enumerate(zip(cases, results)):
        assert row.sources == original.sources and row.direct == original.direct
        if i % 4 == 3:
            assert not row.runtime and row.outcome == "supported"
            assert (
                "native OpenCL shared-memory result differs" in row.unrun
                and "two-lane exchange" in row.unrun
            )
            continue
        assert row.runtime == opencl_compute.RUNTIME and not row.unrun
        assert row.outcome == ("supported" if i % 4 == 0 else "wrong")
        if i % 4 == 1:
            assert "writes outside its output buffer" in row.detail
        if i % 4 == 2:
            assert (
                "64 output words differ." in row.detail
                and "two-lane exchange" in row.detail
            )
            assert "second dispatch starts at word 64" in row.detail
