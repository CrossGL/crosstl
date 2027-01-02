"""Read every output of the three lane-local OpenCL C helper probes."""

import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution, opencl_compute, probes, runner, validators
from tools.coverage.gles_opencl_calls import GROUPS, samples
from tools.coverage.model import Feature, Result

_HELPERS = tuple(
    Feature("opencl", category, name, None, group=GROUPS[name])
    for category, name in (
        ("compute", "invocation-id-in-helper"),
        ("resource", "buffer-in-helper"),
        ("resource", "buffer-element-argument"),
    )
)


def _row(feature, original=True, generated=True):
    source = probes.build(feature, "opencl").source
    return runner._with_sources(
        Result(feature, "input", "supported", validator="clang"),
        source,
        source,
        validators.Verdict(original),
        validators.Verdict(generated),
    )


@pytest.mark.parametrize("feature", _HELPERS)
def test_only_the_checked_direct_helper_can_run(feature, monkeypatch):
    row = _row(feature)
    assert execution.executable(row)
    native, translated = row.sources
    assert not execution.executable(_row(feature, original=False))
    assert not execution.executable(_row(feature, generated=False))
    for bad in (
        replace(row, direct=None),
        replace(row, direction="pair"),
        replace(row, reference="gles"),
        replace(row, storage_offset=1),
        replace(row, storage_format="r32ui"),
        replace(row, partner_target="vulkan"),
        replace(row, validator=""),
        replace(row, validation_timeout="clang"),
        replace(row, feature=replace(feature, group="other")),
        replace(row, feature=replace(feature, category="function")),
        replace(row, feature=replace(feature, target="other")),
        replace(row, feature=replace(feature, stage="fragment")),
        replace(row, sources=(native.replace("2.0f", "3.0f"), translated)),
        replace(row, sources=(native, translated.replace("iin[", "iin[1 + "))),
        replace(row, sources=(native, translated.replace("1, 1, 1", "2, 1, 1"))),
        replace(row, sources=(native, "#define outp bad\n" + translated)),
    ):
        assert not execution.executable(bad)
    operand, words = samples(feature.name)
    assert len(set(map(int, operand))) == len(set(map(int, words))) == 64
    assert execution._UNWRITTEN not in words
    monkeypatch.setattr(execution, "THREADS", 65)
    assert not execution.executable(row)


def test_only_the_address_of_the_same_output_word_can_be_passed_to_grow():
    row = _row(_HELPERS[2])
    native, translated = row.sources
    for expression in ("&outp[i+1]", "(&outp)[i]", "&outp[0]"):
        assert not execution.executable(
            replace(row, sources=(native, translated.replace("&outp[i]", expression)))
        )
    assert not execution.executable(
        replace(
            row, sources=(native, translated.replace("__global float* x", "float* x"))
        )
    )
    stale = replace(row, runtime=opencl_compute.RUNTIME)
    (disabled, missing), used = execution.run(
        [stale, replace(stale, sources=())], "none"
    )
    assert not used and not disabled.runtime and not missing.runtime


@pytest.mark.parametrize("translation", (False, True))
def test_partial_helper_reads_never_compare_as_a_scalar(monkeypatch, translation):
    monkeypatch.setitem(sys.modules, "pyopencl", SimpleNamespace())
    feature = _HELPERS[0]
    native, translated = _row(feature).sources
    words = samples(feature.name)[1]
    for partial in (words[:1], words.view("int32")):
        reads = iter([words, partial] if translation else [partial])
        monkeypatch.setattr(opencl_compute, "_dispatch", lambda *args: next(reads))
        started = []
        verdict = opencl_compute._compare(
            None,
            feature.name,
            feature.group,
            (native, translated),
            lambda: started.append(True),
        )
        assert started == ([True] if translation else [])
        assert set(verdict) == {"unrun"}
        assert ("incomplete" if translation else "native probe") in verdict["unrun"]


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_compares_both_helper_directions_and_both_writebacks():
    rows = []
    expected = []
    for feature in _HELPERS:
        for build in (runner.run_input, runner.run_output):
            row = build(feature, "opencl")
            assert row.outcome == "supported" and execution.executable(row)
            native, translated = row.sources
            rows.append(row)
            expected.append(0)
            changed = translated.replace("2.0f", "3.0f")
            assert changed != translated
            assert validators.validate("opencl", changed, "compute").accepted
            rows.append(replace(row, sources=(native, changed)))
            expected.append(63)  # One operand is zero.
            # Equal damage on both sides cannot stand in for a good native result.
            faulty = native.replace("2.0f", "3.0f")
            assert validators.validate("opencl", faulty, "compute").accepted
            rows.append(
                replace(
                    row,
                    sources=(faulty, changed),
                    direct=replace(row.direct, source=faulty),
                )
            )
            expected.append(None)
            if feature.name == "buffer-element-argument":
                omitted = "".join(
                    line
                    for line in translated.splitlines(keepends=True)
                    if not ("grow(" in line and ", 3);" in line)
                )
                assert omitted != translated
                assert validators.validate("opencl", omitted, "compute").accepted
                rows.append(replace(row, sources=(native, omitted)))
                expected.append(64)

    results, used = execution.run(rows, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME] and len(results) == len(expected) == 20
    for original, row, count in zip(rows, results, expected):
        assert row.sources == original.sources
        if count is None:
            assert row.outcome == "supported" and not row.runtime
            assert (
                "native OpenCL helper result differs" in row.unrun
                and "Native word 0" in row.unrun
            )
            continue
        assert row.runtime == opencl_compute.RUNTIME and not row.unrun
        assert row.outcome == ("wrong" if count else "supported")
        if count:
            assert f"{count} output words differ." in row.detail
