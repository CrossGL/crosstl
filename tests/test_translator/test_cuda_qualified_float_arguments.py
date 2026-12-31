"""Keep the single-precision arguments of CUDA and HIP fminf and fmaxf."""

import re
import shutil
import struct

import pytest

import crosstl
from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen

from .double_values import assert_same_values
from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime

# The first and the last pair round to float before the comparison.
# Each negative zero is compared with a distinct operand.
_A = [1 + 2**-30, -0.0, -1.0, -(2**-160), 0.0, -2.0, 3.0, -1 - 2**-30]
_B = [2.0, 1.0, -0.0, 1.0, -1.0, 1.0, 2.0, -2.0]
BOUNDS = """
extern "C" __global__ void bounds(const double* a, double const* b, float* out) {
    unsigned i = threadIdx.x;
    out[i + 1] = fminf(a[i], b[i]);
    out[i + 65] = fmaxf(a[i], b[i]);
}
"""


def _translate(tmp_path, suffix, target, source):
    path = tmp_path / ("bounds." + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_qualified_arguments_narrow_before_each_extremum(tmp_path, suffix):
    code = _translate(tmp_path, suffix, "cgl", BOUNDS)
    for op in ("fmin", "fmax"):
        assert op + "(f32(a[i]), f32(b[i]))" in code
    metal = _translate(tmp_path, suffix, "metal", BOUNDS)
    assert metal.count("cgl_binary64_to_float(a[i])") == 2
    assert metal.count("cgl_binary64_to_float(b[i])") == 2
    assert "cgl_binary64_fmin" not in metal and "cgl_binary64_fmax" not in metal


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("op", ["fmin", "fmax"])
def test_wider_store_does_not_make_the_operation_double(tmp_path, suffix, op):
    source = (
        BOUNDS.replace("float* out", "double* out")
        .replace("fminf", op + "f")
        .replace("fmaxf", op + "f")
    )
    metal = _translate(tmp_path, suffix, "metal", source)
    # The function runs on floats, and its result is widened for the store.
    call = f"{op}(cgl_double_to_float(a[i]), cgl_double_to_float(b[i]))"
    assert metal.count(call) == 2
    assert re.search(rf"cgl_double_from_float\([\w:]*{re.escape(call)}\)", metal)
    assert_same_values(
        tmp_path, source, [("d", _A), ("d", _B), ("d", [0.0] * 73)], 8, f".{suffix}"
    )
    exact = source.replace(op + "f(", op + "(")
    assert "cgl_binary64_" + op + "(" in _translate(tmp_path, suffix, "metal", exact)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_aliases_and_nested_calls_keep_their_width(tmp_path, suffix):
    source = """
    using Scalar = double;
    typedef Scalar Real;
    extern "C" __global__ void bounds(const Real* a, Real const* b, double* out) {
        unsigned i = threadIdx.x;
        out[i] = ::fmaxf(fminf(a[i+1], b[i]), b[i+2]);
        out[i+64] = fmaxf(fmin(a[i], b[i]), b[i]);
    }
    """
    code = _translate(tmp_path, suffix, "cgl", source)
    assert "fmax(fmin(f32(a[(i + 1)]), f32(b[i])), f32(b[(i + 2)]))" in code
    assert "fmax(f32(fmin(a[i], b[i])), f32(b[i]))" in code
    a, b = [*_A, 4.0], [*_B, 0.5, 1.0]
    assert_same_values(
        tmp_path, source, [("d", a), ("d", b), ("d", [0.0] * 72)], 8, f".{suffix}"
    )


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_known_float_values_need_no_cast(tmp_path, suffix):
    code = _translate(tmp_path, suffix, "cgl", BOUNDS.replace("double", "float"))
    for op in ("fmin", "fmax"):
        assert op + "(a[i], b[i])" in code


def _buffers():
    a = _A * 8
    b = _B * 8
    lower = [1.0, -0.0, -1.0, -0.0, -1.0, -2.0, 2.0, -2.0] * 8
    upper = [2.0, 1.0, -0.0, 1.0, 0.0, 1.0, 3.0, -1.0] * 8
    guard = bytes.fromhex("b3e90167")
    buffers = {
        "a": struct.pack("<64d", *a),
        "b": struct.pack("<64d", *b),
        "out": guard + bytes([0x55]) * 512 + guard,
    }
    expected = dict(buffers, out=guard + struct.pack("<128f", *lower, *upper) + guard)
    return buffers, expected


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_narrowed_bounds_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, "metal", BOUNDS)
    buffers, expected = _buffers()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix,language", [("cu", "cuda"), ("hip", "hip")])
def test_narrowed_bounds_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("bounds." + suffix)
    path.write_text(BOUNDS)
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
    buffers, expected = _buffers()
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())
