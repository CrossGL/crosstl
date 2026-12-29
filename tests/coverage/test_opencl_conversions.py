"""OpenCL C scalar conversions and bit reinterpretations have distinct CrossGL expressions."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    opencl_compute,
    opencl_conversions,
    probes,
    runner,
    validators,
)
from tools.coverage.features import opencl
from tools.coverage.model import Param, Result, Type

HEADER = """
// OpenCL v1.1/1.2/2.0 s6.2.3 - Explicit conversions
float __ovld __cnfn convert_float(float);
float __ovld __cnfn convert_float(int);
float __ovld __cnfn convert_float_rtn(int);
half __ovld __cnfn convert_half_rte(float);
int __ovld __cnfn convert_int_rte(float);
uint __ovld __cnfn convert_uint_sat(float);
long __ovld __cnfn convert_long_rtz(float);
ulong __ovld __cnfn convert_ulong_sat(float);
char __ovld __cnfn convert_char_sat_rte(float);
uchar __ovld __cnfn convert_uchar_rtp(float);
short __ovld __cnfn convert_short_sat_rtn(float);
ushort __ovld __cnfn convert_ushort_sat_rtz(float);
"""

BASE = """
#define as_char(x) __builtin_astype((x), char)
#define as_short(x) __builtin_astype((x), short)
#define as_double(x) __builtin_astype((x), double)
#define as_size_t(x) __builtin_astype((x), size_t)
"""

FEATURES = {
    f.name: opencl.counterpart(f, set())
    for f in opencl.parse(HEADER) + opencl.compiler(BASE, "", "")
}


@pytest.mark.parametrize(
    "name, spelling",
    [
        ("convert_float", "float(a0)"),
        ("convert_float_rtn", "__cgl_convert_float_rtn(a0)"),
        ("convert_ulong_sat", "__cgl_convert_ulong_sat(a0)"),
        ("convert_half_rte", "float16(a0)"),
        ("convert_int_rte", "__cgl_convert_int_rte(a0)"),
        ("convert_uint_sat", "__cgl_convert_uint_sat(a0)"),
        ("convert_long_rtz", "int64_t(a0)"),
        (
            "convert_char_sat_rte",
            "int8_t(clamp(__cgl_convert_int_sat_rte(a0), -128, 127))",
        ),
        ("convert_uchar_rtp", "uint8_t(__cgl_convert_int_rtp(a0))"),
        (
            "convert_short_sat_rtn",
            "int16(clamp(__cgl_convert_int_sat_rtn(a0), -32768, 32767))",
        ),
        (
            "convert_ushort_sat_rtz",
            "uint16(clamp(__cgl_convert_int_sat_rtz(a0), 0, 65535))",
        ),
        ("as_char", "as_type<int8_t>(a0)"),
        ("as_short", "as_type<int16>(a0)"),
        ("as_double", "as_type<double>(a0)"),
        ("as_size_t", "as_type<uint64_t>(a0)"),
    ],
)
def test_opencl_conversions_keep_the_target_and_rounding_mode(name, spelling):
    feature = FEATURES[name]
    assert f"r = {spelling};" in probes.build(feature, "crossgl").source
    assert f"r = {name}(a0);" in probes.build(feature, "opencl").source
    if validators.available("opencl"):
        result = runner.run_output(feature, "opencl")
        assert result.outcome == "supported", result.detail


def test_a_float_conversion_reads_an_integer_instead_of_copying_a_float():
    feature = FEATURES["convert_float"]
    assert feature.signature.params == (Param(Type("int")),)
    for language in ("crossgl", "opencl"):
        assert "int a0 = iin[" in probes.build(feature, language).source


def _row(name="convert_char_sat_rte"):
    feature = FEATURES[name]
    native = probes.build(feature, "opencl").source
    probe = probes.build(feature, "crossgl")
    translated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
    return Result(feature, "output", "supported", sources=(native, translated))


@pytest.mark.parametrize(
    "name",
    [
        "convert_int_rte",
        "convert_uint_sat",
        "convert_char_sat_rte",
        "convert_uchar_rtp",
        "convert_short_sat_rtn",
        "convert_ushort_sat_rtz",
    ],
)
def test_scalar_conversion_layout_requires_an_exact_overload(name):
    row = _row(name)
    assert execution.executable(row)
    other = replace(row.feature.signature, params=(Param(Type("float", (2,))),))
    assert not execution.executable(
        replace(row, feature=replace(row.feature, signature=other))
    )


@pytest.mark.parametrize(
    "expression",
    [
        "barrier(0)",
        "x0; return 0",
        "fin[0]",
        "as_int(*ptr)",
        "f(x0)",
        "(x0 = 0)",
        "x0 /* hidden */",
    ],
)
def test_unrecognized_helper_body_does_not_authorize_dispatch(expression):
    row = _row()
    native, translated = row.sources
    start = translated.index("    return ") + len("    return ")
    changed = (
        translated[:start] + expression + translated[translated.index(";", start) :]
    )
    assert not execution.executable(replace(row, sources=(native, changed)))
    assert not opencl_compute.output_difference(native, changed)


def test_helper_does_not_relax_kernel_layout_or_hide_a_missing_output():
    row = _row()
    native, translated = row.sources
    lost = translated.replace(", __global int* outp", "").replace(
        "outp[i] = ((int)(r));", ""
    )
    assert "omits the final output" in opencl_compute.output_difference(native, lost)
    for source in (
        lost,
        translated.replace("outp[i]", "outp[i + 1]"),
        translated.replace("float* fin", "float4* fin"),
        translated.replace("1, 1, 1", "1, 2, 1"),
        "#define x0 1\n" + translated,
    ):
        assert not execution.executable(replace(row, sources=(native, source)))


@pytest.mark.parametrize(
    ("mode", "ties"),
    [
        ("rte", (0, 2, 0, -2)),
        ("rtz", (0, 1, 0, -1)),
        ("rtp", (1, 2, 0, -1)),
        ("rtn", (0, 1, -1, -2)),
    ],
)
def test_host_rounding_uses_ties_of_both_signs(mode, ties):
    (data,), words = opencl_conversions.prepare(
        f"convert_char_sat_{mode}", execution.THREADS
    )
    actual = dict(zip(data, words.view(np.int32)))
    assert tuple(actual[x] for x in (0.5, 1.5, -0.5, -1.5)) == ties
    assert actual[np.inf] == 127 and actual[-np.inf] == -128
    assert np.all(words[np.isnan(data)] == 0)
    (unsigned,), _ = opencl_conversions.prepare(
        f"convert_uchar_{mode}", execution.THREADS
    )
    assert np.all((unsigned >= 0) & (unsigned <= 255))


@pytest.mark.parametrize(
    ("name", "low", "high"),
    [("convert_int_sat", 0x80000000, 0x7FFFFFFF), ("convert_uint_sat", 0, 0xFFFFFFFF)],
)
def test_host_saturation_uses_full_words_even_when_high_rounds_up_in_binary32(
    name, low, high
):
    (values,), words = opencl_conversions.prepare(name, execution.THREADS)
    assert set(words[values < -(2**33)]) == {low}
    assert set(words[values >= np.float32(high)]) == {high}
    assert set(words[np.isnan(values)]) == {0}


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_conversion_readbacks_separate_reference_and_translation_failures():
    row = _row()
    native, translated = row.sources
    different = translated.replace("rint(a0)", "trunc(a0)")
    dropped = translated.replace("outp[i] = ((int)(r));", "")
    damaged = native.replace("convert_char_sat_rte(", "convert_char_sat_rtz(")
    rows = [
        row,
        replace(row, sources=(native, different)),
        replace(row, sources=(native, dropped)),
        replace(row, sources=(damaged, translated)),
    ]
    assert all(execution.executable(r) for r in rows)
    results, used = execution.run(rows, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME]
    correct, wrong, missing, invalid = results
    assert correct.outcome == "supported" and correct.runtime == opencl_compute.RUNTIME
    for failure in (wrong, missing):
        assert failure.outcome == "wrong" and failure.runtime == opencl_compute.RUNTIME
        assert execution.failure(failure.detail) == execution.DIVERGED
    assert invalid.outcome == "supported" and not invalid.runtime
    assert not invalid.runtime_failures and opencl_conversions.MISMATCH in invalid.unrun
