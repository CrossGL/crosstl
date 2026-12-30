"""Binary64 fmin and fmax on the original CUDA and HIP buffer words."""

import math
import shutil
import struct

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen

from .double_values import assert_same_values, has_no_double
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_conversions import _translate

SOURCE = """
extern "C" __global__ void bounds(const double* a, const double* b, double* out) {
    unsigned i = threadIdx.x;
    double x = a[i];
    out[i+1] = fmin(x, b[i]);
    out[i+65] = fmax(a[i], b[i]);
}
"""


HELPER = """
__device__ double upper(double lhs, double rhs) { return fmax(lhs, rhs); }
"""
OVERLOADS = HELPER + """
__device__ float upper(float lhs, float rhs) { return lhs + rhs; }
"""
FORWARDED = OVERLOADS + SOURCE.replace("fmax(a[i], b[i])", "upper(a[i], b[i])")
COUNTED = (
    FORWARDED.replace("double x =", "unsigned p = i; double x =")
    .replace("fmin(x, b[i])", "fmin(x, b[p++])")
    .replace("upper(a[i], b[i])", "upper(a[i], b[p - 1])")
)


def _same(tmp_path, suffix, source):
    """The program has the values that a device with doubles gives."""
    assert has_no_double(_translate(tmp_path, suffix, source))
    # Mesa takes the ``float`` of a ``double`` for the ``double``, so every value here is a ``float``.
    a = [-1.0, 0.5, 2.0**100, -(2.0**-100), 3.0, 7.25, float("inf"), 4.0]
    b = [2.0, -0.25, 1.0, 2.0**-120, 3.5, -7.5, 1.0, 4.0]
    buffers = [("d", a), ("d", b), ("d", [9.0] * 73)]
    assert_same_values(tmp_path, source, buffers, 8, "." + suffix)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_minmax_uses_the_original_buffer_slots(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert "const device uint64_t* a" in code and "device uint64_t* out" in code
    assert "double" not in code and "float(" not in code
    for op in ("fmin", "fmax"):
        assert code.count("uint64_t cgl_binary64_" + op + "(") == 1


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "value",
    [
        "min(x, b[i])",
        "fminf(x, b[i])",
        "fmin(x, 0.0)",
        "fmin(x, i)",
        "fmin(x + x, b[i])",
    ],
)
def test_mixed_arguments_and_other_operations_compute_in_integers(
    tmp_path, suffix, value
):
    _same(tmp_path, suffix, SOURCE.replace("fmin(x, b[i])", value))


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_user_function_with_a_builtin_spelling_is_not_replaced(tmp_path, suffix):
    user = "__device__ double fmin(double x, double y) { return x; }\n"
    code = _translate(tmp_path, suffix, user + SOURCE)
    assert has_no_double(code) and "cgl_binary64_fmin" not in code
    _same(tmp_path, suffix, user + SOURCE)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_an_exact_forwarder_can_survive_entry_selection(tmp_path, suffix):
    other = SOURCE.replace("bounds", "sum").replace("fmin(x, b[i])", "x + b[i]")
    source = FORWARDED + other
    code = _translate(tmp_path, suffix, source, "bounds")
    assert "uint64_t upper(" in code and "float upper(" not in code
    assert "return cgl_binary64_fmax(lhs, rhs);" in code
    assert "cgl_double_add(" in _translate(tmp_path, suffix, source, "sum")


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "replacement",
    ["lhs + rhs", "max(lhs, rhs)", "fmax(lhs, 1.0)", "fmax(lhs, lhs)"],
)
def test_forwarding_requires_the_complete_signature(tmp_path, suffix, replacement):
    _same(tmp_path, suffix, FORWARDED.replace("fmax(lhs, rhs)", replacement))


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_a_single_helper_takes_the_words(tmp_path, suffix):
    source = FORWARDED.replace(OVERLOADS, HELPER)
    assert "uint64_t upper(" in _translate(tmp_path, suffix, source)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_generated_names_do_not_shadow_locals(tmp_path, suffix):
    source = SOURCE.replace(
        "unsigned i =",
        "unsigned cgl_binary64_fmin = 0; unsigned i = cgl_binary64_fmin +",
    )
    code = _translate(tmp_path, suffix, source)
    assert "uint64_t cgl_binary64_fmin_1(" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_each_argument_is_evaluated_once(tmp_path, suffix):
    code = _translate(tmp_path, suffix, COUNTED)
    assert code.count("p++") == 1 and "upper(a[i], b[p - 1])" in code


def _choose(a, b, maximum):
    x, y = struct.unpack("<dd", struct.pack("<QQ", a, b))
    if math.isnan(x):
        return b | (1 << 51) if math.isnan(y) else b
    if math.isnan(y):
        return a
    if x == y == 0:
        return a & b if maximum else a | b
    return a if (x > y if maximum else x < y) else b


def _example():
    sign = 1 << 63
    infinity = 0x7FF0000000000000
    values = [
        0,
        sign,
        1,
        sign + 1,
        infinity,
        sign + infinity,
        0x7FF8000000000042,
        0xFFF0000000000007,
    ]
    left = [a for a in values for _ in values]
    right = values * len(values)
    expected = [
        _choose(a, b, maximum) for maximum in (False, True) for a, b in zip(left, right)
    ]
    guard = bytes.fromhex("123456789abcdef0")
    buffers = {
        "a": struct.pack("<64Q", *left),
        "b": struct.pack("<64Q", *right),
        "out": guard + bytes([0x55]) * 1024 + guard,
    }
    return buffers, dict(buffers, out=guard + struct.pack("<128Q", *expected) + guard)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_minmax_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, COUNTED)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
def test_minmax_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("bounds." + suffix)
    path.write_text(COUNTED)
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
    buffers, expected = _example()
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())
