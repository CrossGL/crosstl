"""OpenCL C scalar conversions and bit reinterpretations have distinct CrossGL expressions."""

import pytest

from tools.coverage import probes, runner, validators
from tools.coverage.features import opencl
from tools.coverage.model import Param, Type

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
