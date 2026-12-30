"""CUDA and HIP float parameters and exact global overloads of unary math functions."""

import math
import shutil
import struct

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

from .test_memory_pointers import _run, _vulkan_runtime

FUNCTIONS = """
__device__ float roundf(int x) { return x * 7.0f; }
__device__ float floorf(int x) { return x * 8.0f; }
__device__ float ceilf(int x) { return x * 9.0f; }
__device__ float fabsf(int x) { return x * 10.0f; }
"""
KERNEL = """
extern "C" __global__ void check(INPUT a, float* out) {
    unsigned i = blockIdx.x;
    out[i + 1] = ::roundf(a[i]);
    out[i + 9] = ::floorf(a[i]);
    out[i + 17] = ::ceilf(a[i]);
    out[i + 25] = ::fabsf(a[i]);
}
"""


def _translate(tmp_path, suffix, source, target="cgl"):
    path = tmp_path / ("check." + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _results(tmp_path, suffix, source, kind, values, expected):
    assembly = _translate(tmp_path, suffix, source, "vulkan")
    env = _vulkan_runtime() if shutil.which("spirv-as") else None
    if env is None:
        pytest.skip("needs spirv-as and a Vulkan runtime with vkrun")
    guard = -0.1875
    buffers = [(kind, values), ("f", [guard] * 34)]
    before, after = _run(tmp_path, env, assembly, buffers, groups=8)
    assert before == values
    assert struct.pack("<34f", *after) == struct.pack("<34f", guard, *expected, guard)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("pointer", ["const Wide*", "double const *const"])
def test_float_conversion_precedes_rounding(tmp_path, suffix, pointer):
    source = "using Wide = double;\n" + KERNEL.replace("INPUT", pointer)
    code = _translate(tmp_path, suffix, source)
    for name in ("__cgl_round_away", "floor", "ceil", "abs"):
        assert name + "(f32(a[i]))" in code
    # Neighbours on the double grid become exact halves and integers as
    # floats. A negative value that disappears must keep its sign.
    values = [math.nextafter(x, 0) for x in (0.5, -0.5, 1.5, -1.5, 1.0, -1.0)]
    values.extend([-0.0, -1e-60])
    rounded = [1, -1, 2, -2, 1, -1, -0.0, -0.0]
    down = [0, -1, 1, -2, 1, -1, -0.0, -0.0]
    up = [1, -0.0, 2, -1, 1, -1, -0.0, -0.0]
    absolute = [0.5, 0.5, 1.5, 1.5, 1, 1, 0, 0]
    _results(tmp_path, suffix, source, "d", values, rounded + down + up + absolute)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("imported", [False, True])
def test_exact_integer_overloads_are_visible_to_global_calls(
    tmp_path, suffix, imported
):
    declarations = FUNCTIONS
    if imported:
        declarations = "namespace local {" + FUNCTIONS + "}" + """
        using local::roundf, local::floorf, local::ceilf, local::fabsf;
        """
    source = declarations + KERNEL.replace("INPUT", "const int*")
    for target in ("cgl", "metal"):
        code = _translate(tmp_path, suffix, source, target)
        for name in ("roundf", "floorf", "ceilf", "fabsf"):
            assert " = " + name + "(a[i])" in code
    values = list(range(-3, 5))
    _results(
        tmp_path,
        suffix,
        source,
        "i",
        values,
        [k * x for k in (7, 8, 9, 10) for x in values],
    )


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_nested_exact_and_library_calls_evaluate_the_argument_once(tmp_path, suffix):
    source = "namespace local {" + FUNCTIONS + "}" + """
    using local::roundf;
    extern "C" __global__ void check(const int* a, float* out) {
        unsigned i = blockIdx.x;
        unsigned j = i;
        out[i] = ::roundf(::roundf(a[j++]));
        out[i + 8] = ::floorf(a[i]);
        out[i + 16] = local::floorf(a[i]);
    }
    """
    code = _translate(tmp_path, suffix, source)
    assert code.count("j++") == 1
    assert " = __cgl_round_away(roundf(a[(j++)]))" in code
    assert " = floor(f32(a[i]))" in code
    assert " = floorf(a[i])" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_unresolved_overload_does_not_assume_a_float(tmp_path, suffix):
    source = FUNCTIONS + KERNEL.replace("INPUT", "const short*")
    with pytest.raises(TranslationDiagnostic, match="global-math-overload-unsupported"):
        _translate(tmp_path, suffix, source)
