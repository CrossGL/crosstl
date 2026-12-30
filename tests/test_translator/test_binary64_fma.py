"""An explicit fma rounds once, even if the target can split a native shader Fma."""

import math
import re
import struct
import sys

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

_KERNEL = """
extern "C" __global__ void fused(double* outp, const double* src) {
    int i = blockIdx.x;
    double x = src[3*i], y = src[3*i+1], z = src[3*i+2];
    outp[i+1] = __fma_rn(x, y, z);
}
"""
_OPTIONS = {"threadgroup_size": [1, 1, 1]}
_HELPER = "cgl_rule_libm64_fma"
_SMALL = 2.0**-1074
_NORMAL = sys.float_info.min
_LARGE = sys.float_info.max

# x, y, z and the exact product plus z rounded to nearest, ties to even.
_CASES = [
    (1 + 2.0**-27, 1 - 2.0**-27, -1.0, -(2.0**-54)),
    (1 + 2.0**-52, 1 + 2.0**-52, -(1 + 2.0**-51), 2.0**-104),
    (1 + 2.0**-52, 1 - 2.0**-52, -1.0, -(2.0**-104)),
    (_LARGE, 2.0, -_LARGE, _LARGE),
    (_LARGE, -2.0, 1.0, -math.inf),
    (1.0, 2.0**-53, 1.0, 1.0),
    (3.0, 2.0**-53, 1.0, 1 + 2.0**-51),
    (1 + 2.0**-52, 2.0**-53, 1.0, 1 + 2.0**-52),
    (1.0, -(2.0**-54), 1.0, 1.0),
    (_SMALL, 0.5, 0.0, 0.0),
    (-_SMALL, 0.5, 0.0, -0.0),
    (_SMALL, 0.5, _SMALL, 2 * _SMALL),
    (_SMALL, -0.5, _NORMAL, _NORMAL),
    (_NORMAL, 1 - 2.0**-52, -_NORMAL, -_SMALL),
    (_SMALL, _LARGE, 0.0, _SMALL * _LARGE),
    (_SMALL, _SMALL, -_LARGE, -_LARGE),
    (-0.0, 2.0, -0.0, -0.0),
    (-0.0, 2.0, 0.0, 0.0),
    (1.0, -2.0, 2.0, 0.0),
    (-2.0, math.inf, 0.0, -math.inf),
    (_LARGE, _LARGE, -math.inf, -math.inf),
    (math.inf, 0.0, 1.0, math.nan),
    (math.inf, 1.0, -math.inf, math.nan),
    (math.nan, 1.0, 1.0, math.nan),
    (1.0, 2.0, math.nan, math.nan),
]


def _bits(value):
    return struct.pack("<d", value)


@pytest.mark.parametrize(
    "suffix,target",
    [
        (".cu", "vulkan"),
        (".hip", "opengl"),
        (".cu", "directx"),
        (".hip", "slang"),
        (".cu", "rust"),
    ],
)
def test_single_rounding(tmp_path, suffix, target):
    inputs = [value for row in _CASES for value in row[:3]]
    n = len(_CASES)
    result, original = kernel_values(
        tmp_path,
        _KERNEL,
        target,
        [("d", [123.0] * (n + 2)), ("d", inputs)],
        n,
        suffix=suffix,
        source_options=_OPTIONS,
    )
    assert result[0] == result[-1] == 123.0
    assert list(map(_bits, original)) == list(map(_bits, inputs))
    for row, value in zip(_CASES, result[1:-1]):
        expected = row[-1]
        if math.isnan(expected):
            assert math.isnan(value), row
        else:
            assert _bits(value) == _bits(expected), (row, value.hex())


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "slang", "rust"])
def test_fma_quiets_nans_without_losing_sign_or_payload(tmp_path, target):
    # Pass integer words to avoid quieting signaling NaNs on the host.
    # Each row contains one NaN. Neither a preference between multiple
    # NaNs nor the encoding of a newly generated NaN is assumed here.
    one = 0x3FF0000000000000
    quiet = 1 << 51
    guard = 0xA01B04058D113579
    inputs, expected = [], []
    for nan in (
        0x7FF0000000000025,
        0xFFF1456700000000,
        0x7FF8ABCD00000001,
        0xFFF800000000001D,
    ):
        for row in ((nan, one, one), (one, nan, one), (one, one, nan)):
            inputs.extend(row)
            expected.append(nan | quiet)
    n = len(expected)
    result, original = kernel_values(
        tmp_path,
        _KERNEL,
        target,
        [("Q", [guard] * (n + 2)), ("Q", inputs)],
        n,
        suffix=".cu",
        source_options=_OPTIONS,
    )
    assert original == inputs
    assert result == [guard, *expected, guard]


def _translate(tmp_path, source, suffix=".cgl", target="opengl"):
    path = tmp_path / ("kernel" + suffix)
    path.write_text(source, encoding="utf-8")
    options = {} if suffix == ".cgl" else {"source_options": _OPTIONS}
    return crosstl.translate(str(path), backend=target, format_output=False, **options)


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_saved_crossgl_keeps_the_rounding_rule(tmp_path, suffix):
    cgl = _translate(tmp_path, _KERNEL, suffix, "cgl")
    assert "fp_ieee" in cgl and "fma(" in cgl
    assert _HELPER in _translate(tmp_path, cgl)
    assert _HELPER not in _translate(tmp_path, cgl.split("\n", 1)[1])
    separate = _KERNEL.replace("__fma_rn(x, y, z)", "__dadd_rn(__dmul_rn(x, y), z)")
    assert _HELPER not in _translate(tmp_path, separate, suffix)


def test_vector_call_shares_the_scalar_helper(tmp_path):
    source = """#pragma cgl_rules(fp_ieee)
@compute
@workgroup_size(1, 1, 1)
fn probe(@group(0) @binding(0) var<storage, read_write> data: array<f64>) {
    var v: vec2<f64> = vec2<f64>(data[0], data[1]);
    var w: vec2<f64> = fma(v, v, v);
    data[0] = fma(w.x, w.y, v.x);
}
"""
    output = _translate(tmp_path, source)
    assert _HELPER + "_v2(" in output
    definitions = re.findall(rf"double {_HELPER}\([^)]*\)\s*{{", output)
    assert len(definitions) == 1


def test_keep_single_precision_and_user_functions(tmp_path):
    floats = _KERNEL.replace("double", "float").replace("__fma_rn", "__fmaf_rn")
    assert _HELPER not in _translate(tmp_path, floats, ".cu")
    definition = "fn fma(a: f64, b: f64, c: f64) -> f64 { return c; }\n"
    cgl = _translate(tmp_path, _KERNEL, ".cu", "cgl")
    source = cgl.replace("@compute", definition + "@compute")
    assert _HELPER not in _translate(tmp_path, source)


def test_builtin_names_do_not_capture_helper_calls(tmp_path):
    cgl = _translate(tmp_path, _KERNEL, ".cu", "cgl")
    definition = "fn findMSB(v: u32) -> i32 { return 0; }\n"
    source = cgl.replace("@compute", definition + "@compute")
    direct = _translate(tmp_path, cgl)
    assert "findMSB(" in direct
    shadowed = _translate(tmp_path, source)
    assert not re.search(r"findMSB_*\(word", shadowed)
    assert _HELPER in shadowed
    assert _translate(tmp_path, cgl) == direct


def test_refuse_a_shadowed_bit_cast(tmp_path):
    from crosstl.translator.diagnostics import TranslationDiagnostic

    cgl = _translate(tmp_path, _KERNEL, ".cu", "cgl")
    definition = "fn unpackDouble2x32(v: f64) -> vec2<u32> { return vec2<u32>(0u); }\n"
    source = cgl.replace("@compute", definition + "@compute")
    with pytest.raises(
        TranslationDiagnostic, match="requires the built-in unpackDouble2x32"
    ):
        _translate(tmp_path, source)
