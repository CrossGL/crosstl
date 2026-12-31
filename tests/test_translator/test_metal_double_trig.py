"""Full-range binary64 sine and cosine on Metal."""

import math
import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen
from crosstl.translator.semantics.libm_binary64 import (
    Binary64MathError,
    integer_angles,
    trig,
)
from tests.conformance import libm64_accuracy

from .double_values import has_no_double
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_conversions import _translate

SOURCE = """
__device__ float sine(float x) { return sinf(x); }
__device__ double sine(double x) { return sin(x); }
__device__ float cosine(float x) { return cosf(x); }
__device__ double cosine(double x) { return cos(x); }

extern "C" __global__ void transforms(const double *a, double *out) {
    unsigned i = threadIdx.x;
    out[i + 1] = sine(a[i]);
    out[i + 65] = cosine(a[i]);
}
"""


# The user function is live, and the local occupies the accelerated
# helper's name. A builtin bit search here would index the wrong lane.
_SHADOW = (
    "__device__ unsigned findMSB(unsigned x) { return x ^ 1u; }\n"
    + SOURCE.replace(
        "unsigned i = threadIdx.x;",
        "unsigned cgl_rule_libm64_scaled_column = threadIdx.x ^ 1u;\n"
        "    unsigned i = findMSB(cgl_rule_libm64_scaled_column);",
    )
)


@pytest.fixture(scope="module", params=["cu", "hip"])
def sine_and_cosine_shader(tmp_path_factory, request):
    return _translate(tmp_path_factory.mktemp("trig"), request.param, SOURCE)


def test_inexact_range_reduction_digit_has_a_typed_diagnostic():
    high, low = trig.PIO2_CHUNKS[0]
    with pytest.raises(
        Binary64MathError, match="exact 24-bit digit of pi/2 at index 0"
    ):
        integer_angles._pi_digit(0, (high, low | 1))


def test_both_operations_share_one_range_reduction(sine_and_cosine_shader):
    code = sine_and_cosine_shader
    assert has_no_double(code)
    assert code.count("Copyright (C) 1993 by Sun Microsystems") == 1
    assert code.count("uint4 cgl_rule_libm64_two_over_pi(") == 1
    assert code.count("ulong3 cgl_rule_libm64_rem_pio2_large(") == 1
    assert code.count("ulong3 cgl_rule_libm64_rem_pio2(") == 1
    for op in ("sin", "cos"):
        assert code.count(f"uint64_t cgl_rule_libm64_k{op}(") == 1
        assert f"return cgl_rule_libm64_{op}(x);" in code
    large = code.split("ulong3 cgl_rule_libm64_rem_pio2_large(")[1].split("\n}")[0]
    assert large.count("cgl_rule_libm64_two_over_pi(") == 4
    for i in range(4):
        assert f"uint4 words{i} = cgl_rule_libm64_two_over_pi(" in large
    assert large.count("= uint64_t(firstPair ?") == 11
    assert "uint64_t cgl_rule_libm64_scaled_column(" in code
    assert "cgl_rule_libm64_scaled_column(" in large
    assert "cgl_double_mul(" not in large


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_scalar_trig_preserves_the_index_and_live_float_helpers(tmp_path, suffix):
    direct = """
    extern "C" __global__ void store(const double *a, double *out) {
        unsigned cgl_rule_libm64_two_over_pi = threadIdx.x;
        unsigned cgl_rule_libm64_scaled_column = 0;
        out[cgl_rule_libm64_scaled_column] = sin(a[cgl_rule_libm64_two_over_pi++]);
    }
    """
    narrow = """
    extern "C" __global__ void small(const float *b, float *dst) {
        dst[threadIdx.x] = cosf(b[threadIdx.x]);
    }
    """
    mixed = _translate(tmp_path, suffix, direct + narrow)
    assert mixed.count("cgl_rule_libm64_two_over_pi++") == 1
    assert "cgl_rule_libm64_sin(" in mixed
    assert "cgl_rule_libm64_cos(" not in mixed
    assert mixed.count("float cgl_rule_libm_cos(") == 1
    assert mixed.count("float cgl_rule_libm_trig(") == 1
    assert "cgl_rule_libm_sin(" not in mixed
    assert "cgl_rule_libm64_" not in _translate(tmp_path, suffix, narrow)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_only_double_intrinsics_use_the_large_angle_reduction(tmp_path, suffix):
    source = """
    extern "C" __global__ void store(const double *a, double *out) {
        out[0] = sin(a[0]);
    }
    """
    for op in ("sin", "cos"):
        direct = source.replace("sin(", op + "(")
        for narrowed in (
            direct.replace(op + "(", op + "f("),
            direct.replace("a[0]);", "float(a[0]));"),
        ):
            code = _translate(tmp_path, suffix, narrowed)
            assert "cgl_rule_libm64_" not in code
            assert f"cgl_rule_libm_{op}(cgl_double_to_float(a[0]))" in code
        user = f"__device__ double {op}(double x) {{ return -x; }}\n"
        code = _translate(tmp_path, suffix, user + direct)
        assert "cgl_rule_libm64_" not in code
        assert f"out[0] = {op}_fn(a[0]);" in code
        assert "return cgl_double_neg(x);" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_bit_search_shadowing_does_not_leak_between_programs(tmp_path, suffix):
    standard = _translate(tmp_path, suffix, SOURCE)
    shadow = "__device__ int findMSB(unsigned x) { return x; }\n"
    for source in (shadow + SOURCE, _SHADOW):
        code = _translate(tmp_path, suffix, source)
        helper = code.split("uint64_t cgl_rule_libm64_scaled_column(")[1].split("\n}")[
            0
        ]
        assert "findMSB" not in helper and "clz(" not in helper
        assert "word >> 1u" in helper
        assert "cgl_rule_libm64_rem_pio2_large(" in code
    renamed = "__device__ unsigned clz(unsigned x) { return x; }\n"
    accelerated = _translate(tmp_path, suffix, renamed + SOURCE)
    assert "uint clz_fn(uint x)" in accelerated
    assert "cgl_rule_libm64_scaled_column(" in accelerated
    assert _translate(tmp_path, suffix, SOURCE) == standard


def _bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _float(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


_GUARD = bytes.fromhex("e7ad29102b468435")


def _example():
    # Include both range reduction paths and a value unusually close to
    # a multiple of pi/2 despite a binary exponent above 800.
    positive = [
        0,
        1,
        (1 << 52) - 1,
        1 << 52,
        0x7FEFFFFFFFFFFFFF,
        0x7FF0000000000000,
        0x7FF0000000000001,
        0x7FF8000000000011,
        0x413921FBFFFFFFFF,
        0x413921FC00000000,
        _bits(1.0),
    ]
    for x in (
        2.0**-28,
        math.pi / 4,
        math.pi / 2,
        math.pi,
        # Two large range-reduction cases near the upper end of the
        # observed error for sine and cosine, respectively.
        _float(0x756921FB54442D08),
        _float(0x592921FB54442D2F),
        6381956970095103 * 2.0**797,
    ):
        positive.extend((_bits(x) - 1, _bits(x), _bits(x) + 1))
    return _buffers(positive)


def _chunk_boundaries(powers):
    # Move the binary point across a digit boundary and start the
    # next chunk. Repeat near the high end of the exponent range.
    positive = []
    for power in powers:
        center = _bits(math.ldexp(math.pi / 2, power))
        positive.extend((_bits(2.0**power), center - 1, center, center + 1))
    return _buffers(positive)


def _cases():
    yield _example()
    yield _chunk_boundaries((47, 48, 49, 50, 1007, 1008, 1009, 1010))
    # The first 24-bit digit can occupy any lane of a four-word load.
    # Cross from lane 1 to 2, 2 to 3 and 3 to the next block.
    yield _chunk_boundaries((73, 74, 97, 98, 121, 122, 985, 986))


def _buffers(positive):
    words = positive + [x | (1 << 63) for x in positive]
    return {
        "a": struct.pack("<64Q", *words),
        "out": _GUARD + bytes([0x55]) * 1024 + _GUARD,
    }


def _check(buffers, actual):
    source, output = actual
    assert source == buffers["a"]
    assert output[:8] == output[-8:] == _GUARD
    inputs = struct.unpack("<64Q", source)
    results = struct.unpack("<128Q", output[8:-8])
    for op, words in (("sin", results[:64]), ("cos", results[64:])):
        for bits, word in zip(inputs, words):
            x = _float(bits)
            if math.isnan(x):
                assert word == bits | (1 << 51)
            elif math.isinf(x):
                assert word == 0x7FF8000000000000
            elif abs(x) < 2.0**-28:
                assert word == (bits if op == "sin" else _bits(1.0))
            else:
                exact = libm64_accuracy.reference(op, x)
                error = libm64_accuracy.ulp_error(_float(word), exact)
                assert error < 1.0, (op, x, _float(word), error)


@pytest.mark.parametrize("source", [SOURCE, _SHADOW], ids=["regular", "shadow"])
@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_sine_and_cosine_on_metal(tmp_path, suffix, source):
    sine_and_cosine_shader = _translate(tmp_path, suffix, source)
    for buffers in _cases():
        after = _run_metal(sine_and_cosine_shader, buffers, threads=64)
        _check(buffers, [after["a"], after["out"]])


@pytest.mark.parametrize("suffix,language", [("cu", "cuda"), ("hip", "hip")])
@pytest.mark.parametrize("source", [SOURCE, _SHADOW], ids=["regular", "shadow"])
def test_sine_and_cosine_on_vulkan(tmp_path, suffix, language, source):
    path = tmp_path / ("transforms." + suffix)
    path.write_text(source)
    target = ct._target_program(
        str(path),
        "metal",
        language,
        include_paths=None,
        defines=None,
        source_options={"threadgroup_size": [64, 1, 1]},
        entry_point=None,
    )
    assembly = get_codegen("vulkan").generate(target.program)
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    for buffers in _cases():
        _check(buffers, _run(tmp_path, env, assembly, buffers.values()))
