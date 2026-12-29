"""Bounded float-vector operations on the direct PoCL rows."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    opencl_compute,
    opencl_float_vectors,
    probes,
    runner,
)
from tools.coverage.features import opencl
from tools.coverage.model import Result

_HEADER = """
// OpenCL v2.0 s6.13.7 - Vector Data Load and Store Functions
float4 __ovld vload4(size_t, const float *);
void __ovld vstore4(float4, size_t, float *);
// OpenCL v2.0 s6.13.9 - Miscellaneous Vector Functions
float2 __ovld shuffle(float2, uint2);
float2 __ovld shuffle2(float2, float2, uint2);
// OpenCL v2.0 s6.13.5 - Geometric Functions
float4 __ovld cross(float4, float4);
"""
_CATALOG = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(_HEADER)}
_NAMES = ("vloadn", "vstoren", "shuffle", "shuffle2", "cross")


@pytest.fixture(scope="module", params=_NAMES)
def row(request):
    f = _CATALOG[request.param]
    native = probes.build(f, "opencl").source
    hub = runner.translate(native, ".cl", "cgl", "opencl")
    source = runner.translate(hub, ".cgl", "opencl", "cgl")
    return Result(f, "input", "supported", sources=(native, source))


def test_only_the_known_direct_layout_is_eligible(row):
    assert opencl_compute.accepts(row)
    assert not opencl_compute.accepts(replace(row, into="spirv"))
    assert not opencl_compute.accepts(replace(row, reference="opencl"))
    for bad in (
        {"signature": None},
        {"spelling": "unknown"},
        {"crossgl": "other"},
        {"stage": "vertex"},
        {"group": "other"},
        {"extension": "cl_khr_fp16"},
    ):
        assert not opencl_compute.accepts(
            replace(row, feature=replace(row.feature, **bad))
        )
    native, source = row.sources
    # Missing stores can be measured against the sentinel, unsafe accesses cannot.
    missing = source.replace("outp[i] = r;", "")
    assert missing != source and opencl_compute.accepts(
        replace(row, sources=(native, missing))
    )
    assert not opencl_compute.accepts(
        replace(row, sources=(native.replace("outp[i] = r;", ""), source))
    )
    for before, after in (
        ("outp[i]", "outp[i + 1]"),
        ("outp[i]", "outp[i++]"),
        ("* outp", "* other"),
        ("fin[(i + 0u)]", "fin[(i + 99u)]"),
        ("outp[i]", "barrier(0); outp[i]"),
        ("outp[i]", "i += 1; outp[i]"),
        ("__kernel", "#define i 0\n__kernel"),
    ):
        bad = source.replace(before, after)
        assert bad != source
        assert not opencl_compute.accepts(replace(row, sources=(native, bad)))


@pytest.mark.parametrize("name", ["vloadn", "vstoren"])
def test_private_array_access_requires_a_bounded_four_lane_slot(name):
    f = _CATALOG[name]
    source = probes.build(f, "opencl").source
    index = "a0" if name == "vloadn" else "a1"
    for before, after in (
        ("[16]", "[15]"),
        ("% 4u", "% 5u"),
        ("* 4u", "* 8u"),
        ("+ 3u]", "+ 4u]"),
        (f"{index}, a", "4u, a"),
        (f"{index} % 4u;", f"{index} % 4u;\n    ++{index};"),
        ("outp[i]", "outp[i + 1u]"),
    ):
        changed = source.replace(before, after)
        assert changed != source
        for pair in ((source, changed), (changed, source)):
            assert not opencl_compute.accepts(
                Result(f, "input", "supported", sources=pair)
            )


def test_shuffle_helper_cannot_read_outside_a_vector():
    f = _CATALOG["shuffle2"]
    native = probes.build(f, "opencl").source
    hub = runner.translate(native, ".cl", "cgl", "opencl")
    source = runner.translate(hub, ".cgl", "opencl", "cgl")
    for bad in (
        source.replace("x_lane & 1u", "x_lane & 3u"),
        source.replace("return (float2)", "return extra[0] + (float2)"),
        source.replace("if (", "while ("),
    ):
        assert source != bad
        assert not opencl_compute.accepts(
            Result(f, "input", "supported", sources=(native, bad))
        )


@pytest.mark.parametrize("name", _NAMES)
def test_all_lanes_have_independently_determined_words(name):
    inputs, words = opencl_float_vectors.prepare(name)
    data = inputs[0]
    assert words.dtype == np.uint32 and execution._UNWRITTEN not in words
    assert len(words) == execution.THREADS * (2 if name.startswith("shuffle") else 4)
    if name != "cross":
        assert set(inputs[1][: execution.THREADS] % 4) == set(range(4))
        assert inputs[1].max() == 0xFFFFFFFF
    for i, actual in enumerate(words.reshape(execution.THREADS, -1)):
        if name == "cross":
            a, b, c, _, x, y, z, _ = map(int, data[i : i + 8])
            values = [b * z - c * y, c * x - a * z, a * y - b * x, 0]
        elif name.startswith("shuffle"):
            width = 2 if name == "shuffle" else 4
            values = [data[i + int(k) % width] for k in inputs[1][i : i + 2]]
        else:
            values = data[i : i + 4]
        np.testing.assert_array_equal(
            actual, np.asarray(values, np.float32).view(np.uint32)
        )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_checks_the_last_lane_of_every_vector_and_the_native_reference():
    cases = []
    offsets = []
    for name in _NAMES:
        for build in (runner.run_input, runner.run_output):
            row = build(_CATALOG[name], "opencl")
            assert row.outcome == "supported" and execution.executable(row)
            native, generated = row.sources
            swizzle = "xx" if name.startswith("shuffle") else "xyzz"
            bad = generated.replace("outp[i] = r;", f"outp[i] = r.{swizzle};")
            reference = native.replace("outp[i] = r;", f"outp[i] = r.{swizzle};")
            assert bad != generated and native != reference
            if row.direction == "output" and name in ("vloadn", "vstoren"):
                index = "a0" if name == "vloadn" else "a1"
                fixed = generated.replace(f"{index}, a", "0u, a")
                assert generated != fixed
                offsets.append(replace(row, sources=(native, fixed)))
            cases.extend(
                (
                    row,
                    replace(row, sources=(native, bad)),
                    replace(row, sources=(reference, bad)),
                )
            )
    assert len(offsets) == 2
    rows, used = execution.run(cases + offsets, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME] and len(rows) == len(cases) + 2
    for offset in rows[-2:]:
        assert offset.outcome == "wrong" and offset.runtime == opencl_compute.RUNTIME
    rows = rows[:-2]
    for ok, wrong, missing in zip(rows[::3], rows[1::3], rows[2::3]):
        assert ok.outcome == "supported" and ok.runtime == opencl_compute.RUNTIME
        assert wrong.outcome == "wrong" and wrong.runtime == opencl_compute.RUNTIME
        assert "output words differ" in wrong.detail
        assert missing.outcome == "supported" and not missing.runtime
        assert (
            opencl_float_vectors.MISMATCH in missing.unrun
            and "Native word" in missing.unrun
        )
