"""CUDA and HIP binary32 atan2 on targets without the C special cases."""

import shutil

import numpy as np
import pytest

from crosstl import translate
from tests.conformance.portable_math_eval import evaluate
from tests.test_translator.test_metal_builtin_ownership import _compile, _run

SOURCE = """__global__ void angles(const float *inp, float *outp) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int cgl_rule_pm_atan2 = 2 * i;
    outp[2*i] = atan2f(inp[cgl_rule_pm_atan2++], inp[2*i+1]);
    outp[2*i+1] = (float)cgl_rule_pm_atan2;
}"""


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"angles.{suffix}"
    path.write_text(source, encoding="utf-8")
    return translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_atan2f_evaluates_once_and_keeps_user_locals(tmp_path, suffix):
    glsl = _translate(tmp_path, SOURCE, suffix, "opengl")
    assert glsl.count("cgl_rule_pm_atan2++") == 1
    assert "cgl_rule_pm_atan2_1(inp[" in glsl
    assert "precise float" in glsl
    assert "atan(" not in glsl
    _compile(glsl, "opengl", tmp_path)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_atan2f_spirv_preserves_quadrants_and_precision(tmp_path, suffix):
    assembly = _translate(tmp_path, SOURCE, suffix, "vulkan")
    assert assembly.count("OpFunctionCall") == 1
    assert "Atan2" not in assembly
    assert "NoContraction" in assembly
    if shutil.which("spirv-as") and shutil.which("spirv-val"):
        source = tmp_path / "angles.spvasm"
        source.write_text(assembly, encoding="utf-8")
        binary = tmp_path / "angles.spv"
        _run(["spirv-as", "--target-env", "vulkan1.1", str(source), "-o", str(binary)])
        _run(["spirv-val", "--target-env", "vulkan1.1", str(binary)])


@pytest.mark.parametrize("name", ["atan2", "atan2f"])
def test_user_function_is_not_a_math_call(tmp_path, name):
    user = f"__device__ float {name}(float y, float x) {{ return y + x; }}\n"
    code = SOURCE.replace("cgl_rule_pm_atan2", "k").replace("atan2f", name)
    glsl = _translate(tmp_path, user + code, "cu", "opengl")
    assert "cgl_rule_pm_atan2" not in glsl
    assert f"{name}(inp[" in glsl
    assert "return (y + x);" in glsl


def test_binary64_keeps_the_double_math_helper(tmp_path):
    source = SOURCE.replace("atan2f", "atan2").replace("float", "double")
    glsl = _translate(tmp_path, source, "cu", "opengl")
    assert "cgl_rule_libm64_atan2(inp[" in glsl
    assert "cgl_rule_pm_atan2_1(" not in glsl


def test_binary32_helper_on_signed_axes_infinities_and_subnormal_ratios():
    words = np.array(
        [
            0,
            1,
            2,
            0x007FFFFF,
            0x00800000,
            0x00800001,
            # This ratio used to lose three ulps in the pi/4 subtraction.
            0x3ECEBEC9,
            0x3F69C5BC,
            0x3F800000,
            0x40000000,
            0x7F7FFFFF,
            0x7F800000,
            0x7FC12345,
        ],
        np.uint32,
    )
    values = np.concatenate([words, words | np.uint32(0x80000000)]).view(np.float32)
    y, x = (a.ravel() for a in np.meshgrid(values, values))
    got = evaluate("atan2", y, x)
    want = np.arctan2(y.astype(np.float64), x.astype(np.float64)).astype(np.float32)
    assert np.array_equal(np.isnan(got), np.isnan(want))
    valid = ~np.isnan(want)
    assert np.array_equal(np.signbit(got[valid]), np.signbit(want[valid]))
    axes = valid & ((x == 0) | (y == 0) | np.isinf(x) | np.isinf(y))
    assert np.array_equal(got[axes].view(np.uint32), want[axes].view(np.uint32))
    delta = got[valid].view(np.uint32).astype(np.int64) - want[valid].view(np.uint32)
    assert np.max(np.abs(delta)) <= 2
