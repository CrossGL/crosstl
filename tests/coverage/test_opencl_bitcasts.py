"""The PoCL comparator preserves every bit of the chosen scalar as_type overloads."""

import os
import re
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, opencl_bitcasts, opencl_compute, probes, runner
from tools.coverage.features import opencl
from tools.coverage.model import Param, Result, Signature, Type

HEADER = """
#define as_char(x) __builtin_astype((x), char)
#define as_uchar(x) __builtin_astype((x), uchar)
#define as_float(x) __builtin_astype((x), float)
#define as_int(x) __builtin_astype((x), int)
#define as_uint(x) __builtin_astype((x), uint)
"""
FEATURES = {
    f.name: opencl.counterpart(f, set()) for f in opencl.compiler(HEADER, "", "")
}


def _row(name):
    feature = FEATURES[name]
    native = probes.build(feature, "opencl").source
    imported = runner.translate(native, ".cl", "cgl", "opencl")
    generated = runner.translate(imported, ".cgl", "opencl", "cgl")
    return Result(feature, "input", "supported", sources=(native, generated))


@pytest.mark.parametrize("name", ["as_float", "as_int", "as_uint"])
def test_each_scalar_cast_checks_the_original_storage_bits(name):
    result = _row(name)
    assert execution.executable(result)
    assert opencl_compute.scalar_check(name, "as-type") is opencl_bitcasts
    (data,), expected = opencl_bitcasts.prepare(
        name, execution.THREADS + execution.SPAN
    )
    assert data.dtype == (np.int32 if name == "as_float" else np.float32)
    np.testing.assert_array_equal(data.view(np.uint32), expected)
    values = set(expected[: execution.THREADS])
    assert {0, 0x80000000, 0x00800000, 0xFF7FFFFF, 0x3F800001, 0xBF800001} <= values
    assert execution._UNWRITTEN not in values
    assert np.isfinite(expected.view(np.float32)).all()


def test_only_equal_width_scalar_layouts_are_eligible():
    result = _row("as_float")
    wrong = Signature(Type("float"), (Param(Type("uint")),))
    assert not execution.executable(
        replace(result, feature=replace(result.feature, signature=wrong))
    )
    assert not execution.executable(
        replace(
            result,
            sources=tuple(
                s.replace("int* iin", "uint* uin").replace("iin[", "uin[")
                for s in result.sources
            ),
        )
    )
    assert not opencl_compute.scalar_check("as_int", "integer")
    assert not opencl_compute.scalar_check("as_half", "as-type")


@pytest.mark.parametrize("name", ["as_char", "as_uchar"])
def test_the_same_eight_bits_have_different_signed_and_unsigned_storage_words(name):
    row = _row(name)
    assert execution.executable(row)
    feature = row.feature
    other = replace(feature.signature, params=(Param(Type("int")),))
    assert not execution.executable(
        replace(row, feature=replace(feature, signature=other))
    )
    (data,), expected = opencl_bitcasts.prepare(
        name, execution.THREADS + execution.SPAN
    )
    assert data.dtype == (np.uint32 if name == "as_char" else np.int32)
    assert expected.dtype == np.uint32
    assert execution._UNWRITTEN not in expected
    low = {int(x) & 255 for x in data[: execution.THREADS]}
    assert set(range(16)) <= low
    assert all(bit in low and (255 ^ bit) in low for bit in (1 << i for i in range(8)))
    for x, actual in zip(data, expected):
        byte = int(x) & 255
        if name == "as_char" and byte >= 128:
            byte -= 256
        assert int(actual) == byte & 0xFFFFFFFF


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_bypassing_the_byte_cast_breaks_either_direction_on_pocl():
    def bypass(source):
        altered, count = re.subn(r"outp\[i\] = .*;", "outp[i] = a0;", source)
        assert count == 1 and altered != source
        return altered

    cases = []
    for name in ("as_char", "as_uchar"):
        for build in (runner.run_input, runner.run_output):
            row = build(FEATURES[name], "opencl")
            assert row.outcome == "supported" and execution.executable(row)
            native, translated = row.sources
            bad = bypass(translated)
            cases.extend(
                [
                    row,
                    replace(row, sources=(native, bad)),
                    replace(row, sources=(bypass(native), bad)),
                ]
            )
    rows, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert len(rows) == len(cases) and used == [opencl_compute.RUNTIME]
    for good, wrong, missing in zip(rows[::3], rows[1::3], rows[2::3]):
        assert good.runtime == wrong.runtime == opencl_compute.RUNTIME
        assert good.outcome == "supported" and wrong.outcome == "wrong"
        assert "0x00000080" in wrong.detail and "0xffffff80" in wrong.detail
        assert missing.outcome == "supported" and not missing.runtime
        assert opencl_bitcasts.MISMATCH in missing.unrun


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_bit_cast_signs_and_failed_references():
    cases = []
    for name in ("as_float", "as_int", "as_uint"):
        row = _row(name)
        source, translated = row.sources
        call = f"{name}(a0)"
        # Change only the sign of zero. Numeric equality cannot distinguish it.
        wrong = (
            "as_float(a0 == (-2147483647 - 1) ? 0 : a0)"
            if name == "as_float"
            else f"{name}(a0 == 0.0f ? 0.0f : a0)"
        )
        assert call in translated and call in source
        masked = translated.replace(call, wrong)
        cases += [
            row,
            replace(row, sources=(source, masked)),
            replace(row, sources=(source.replace(call, wrong), masked)),
        ]
    rows, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME] and len(rows) == 9
    for good, wrong, invalid in zip(rows[::3], rows[1::3], rows[2::3]):
        assert good.outcome == "supported" and good.runtime == opencl_compute.RUNTIME
        assert wrong.outcome == "wrong" and wrong.runtime == opencl_compute.RUNTIME
        assert "0x00000000" in wrong.detail and "0x80000000" in wrong.detail
        assert invalid.outcome == "supported" and not invalid.runtime
        assert opencl_bitcasts.MISMATCH in invalid.unrun
        assert "is 0x00000000, expected 0x80000000." in invalid.unrun
