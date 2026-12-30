"""Measure complete OpenCL programs with declarations and helper bodies."""

import os
import re
from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    gles_from_opencl,
    opencl_compute,
    pairs,
    probes,
    validators,
)
from tools.coverage.model import DirectCompute, Feature, Result


@pytest.mark.parametrize(
    "category,name",
    [
        ("control-flow", "function-call"),
        ("control-flow", "aggregate-inout-parameter"),
        ("operator", "indexed-compound-assignment"),
        ("type", "constant-array-size"),
        ("type", "nested-member-assignment"),
    ],
)
def test_only_the_complete_native_program_is_eligible(category, name):
    feature = Feature("opencl", category, name, None)
    source = probes.build(feature, "opencl").source
    row = Result(
        feature,
        "pair",
        "supported",
        into="gles",
        direct=DirectCompute(feature, source),
        sources=(source, "shader"),
    )
    assert execution.executable(row)
    assert opencl_compute._interface(source) is None
    entry = gles_from_opencl._entry(source)
    assert entry != source and opencl_compute._interface(entry)
    for unsafe in (
        entry,
        source + entry,
        "#define outp iin\n" + source,
        source.replace("outp[i]", "outp[0]"),
        source.replace("outp[i]", "outp[i + 1u]"),
    ):
        assert unsafe != source
        assert not execution.executable(replace(row, sources=(unsafe, "shader")))


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PoCL and llvmpipe",
)
def test_complete_programs_catch_lost_updates_in_helpers_and_nested_members():
    rows = []
    for category, name, before, after in (
        ("control-flow", "function-call", "x * 2.0", "x * 3.0"),
        ("control-flow", "aggregate-inout-parameter", "q.b = 3.0", "q.b = 4.0"),
        ("control-flow", "out-parameter-forwarding", "s * 2.0", "s * 1.0"),
        ("operator", "indexed-compound-assignment", "*= 4.0", "+= 4.0"),
        ("type", "nested-member-assignment", "+= 8.0", "+= 4.0"),
        ("type", "constant-array-size", "* 8192.0", "* 4096.0"),
    ):
        f = Feature("opencl", category, name, None)
        row = pairs.run_pair(f, "opencl", "gles", replace(f, language="gles"))
        assert execution.executable(row), row
        native, translated = row.sources
        assert native == probes.build(f, "opencl").source
        assert validators.validate("opencl", native, "compute", "probe").accepted
        assert translated.count(before) == 1
        rows.extend(
            (row, replace(row, sources=(native, translated.replace(before, after))))
        )
    checked, devices = execution.run(rows, gles_from_opencl.RUNTIME)
    assert set(devices) == set(gles_from_opencl.DEVICES)
    for i in range(0, len(rows), 2):
        accurate, changed = checked[i : i + 2]
        assert (
            accurate.outcome == "supported"
            and accurate.runtime == gles_from_opencl.RUNTIME
        ), accurate
        assert (
            changed.outcome == "wrong" and execution.DIVERGED in changed.detail
        ), changed


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PoCL and llvmpipe",
)
def test_opencl_constants_reserve_bindings_even_if_es_folds_them():
    rows = []
    for name, first in (
        ("constant-array", 1),
        ("reserved-global-name", 2),
        ("constant-expression", 4),
    ):
        feature = Feature("opencl", "type", name, None)
        row = pairs.run_pair(
            feature, "opencl", "gles", replace(feature, language="gles")
        )
        assert execution.executable(row)
        source, shader = row.sources
        assert row.storage_offset == pairs._storage_offset("opencl", source) == first
        # Keep the same declarations, types, order and body. Moving the
        # entire interface to zero must still be reported as a mismatch.
        packed = re.sub(
            r"binding = (\d+)",
            lambda found: "binding = " + str(int(found[1]) - first),
            shader,
        )
        assert "binding = 0" in packed and "binding = 0" not in shader
        assert validators.validate("gles", packed, "compute").accepted
        rows.extend((row, replace(row, sources=(source, packed))))
    checked, _ = execution.run(rows, gles_from_opencl.RUNTIME)
    for i in range(0, len(rows), 2):
        good, rebound = checked[i : i + 2]
        assert (
            good.outcome == "supported" and good.runtime == gles_from_opencl.RUNTIME
        ), good
        assert (
            rebound.outcome == "wrong" and execution.REBOUND in rebound.detail
        ), rebound
