"""Binary32 zero products when a GLSL driver specializes a loop's integer scale."""

import os
import subprocess
import sys

import pytest

from tools.coverage import (
    execution,
    gles_compute,
    linking,
    opencl_compute,
    runner,
    validators,
)

_SOURCE = """__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void probe(__global float* fin, __global int* iin, __global float* outp) {
    uint i = get_global_id(0);
    float values[4];
    for (int slot = 0; slot < 4; slot++) {
        values[slot] = (float)(slot - 1) * fin[i];
    }
    outp[i] = values[iin[i] & 3];
}
"""
_PRODUCT = "crossgl_ieee_scaled_product_float"


def _translate(source, target):
    return runner.translate(source, ".cl", runner.OUTPUT_BACKENDS[target], "opencl")


@pytest.mark.parametrize(
    "target,header", [("gles", "#version 310 es"), ("glsl", "#version 430 core")]
)
def test_direct_and_saved_products_keep_the_existing_version(target, header):
    translated = _translate(_SOURCE, target)
    saved = runner.translate(_SOURCE, ".cl", "cgl", "opencl")
    assert (
        runner.translate(saved, ".cgl", runner.OUTPUT_BACKENDS[target], "cgl")
        == translated
    )
    assert translated.startswith(header)
    assert translated.count(_PRODUCT + "(") == 2
    assert "0x7fc00000u" in translated
    assert "leftBits ^ rightBits" in translated
    ordinary = saved[saved.index("@compute") :]
    assert _PRODUCT not in runner.translate(
        ordinary, ".cgl", runner.OUTPUT_BACKENDS[target], "cgl"
    )


def test_only_eligible_scales_reach_the_helper_once():
    source = _SOURCE.split("    float values")[0] + """
    float a = fin[i] * 0;
    float b = -0.0f * fin[i];
    float c = fin[i] * iin[i];
    float d = fin[i] * (float)iin[i]++;
    float e = fin[i] * fin[i];
    float f = (float)iin[i] * 8.0f;
    int k = iin[i] * 0;
    float g = -(float)iin[i] * 8.0f;
    float h = fin[i] * (float)3;
    outp[i] = a + b + c + d + e + f + k + g + h;
}
"""
    output = _translate(source, "gles")
    assert output.count(_PRODUCT + "(") == 6
    assert output.count("iin[i]++") == 1
    assert "fin[i] * fin[i]" in output
    assert "float(iin[i]) * 8.0" in output
    assert "iin[i] * 0" in output


def test_user_function_keeps_its_name_when_a_helper_is_needed():
    source = f"float {_PRODUCT}(float x) {{ return x; }}\n" + _SOURCE.replace(
        "* fin[i]", f"* {_PRODUCT}(fin[i])"
    )
    result = _translate(source, "gles")
    assert f"float {_PRODUCT}(float x)" in result
    assert result.count(f"{_PRODUCT}_2(") == 2
    assert result.count(f"{_PRODUCT}(fin[i])") == 1


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires PoCL and llvmpipe",
)
@pytest.mark.parametrize("target", ["gles", "glsl"])
def test_real_driver_keeps_each_sign_and_nonfinite_product(target):
    # Use a fresh process for each EGL context, as the linking worker does.
    subprocess.run(
        [sys.executable, "-m", "tests.coverage.test_opencl_scaled_products", target],
        env={**os.environ, "LIBGL_ALWAYS_SOFTWARE": "1"},
        timeout=90,
        check=True,
    )


def _run(target):
    import moderngl
    import numpy as np

    source = _translate(_SOURCE, target)
    for language, shader in (("opencl", _SOURCE), (target, source)):
        check = validators.validate(language, shader, "compute")
        assert check.accepted, check.log
    # All four scales, both zero signs, ordinary negative values, infinities and NaN.
    indices = np.arange(execution.THREADS, dtype=np.int32) // 16
    words = np.resize(
        np.array([0.0, -0.0, -1.0, 2.5, -3.75, np.inf, -np.inf, np.nan], np.float32),
        execution.THREADS,
    )
    guard = np.full(execution.THREADS + 8, execution._UNWRITTEN, np.uint32)
    with np.errstate(invalid="ignore"):
        expected = words * (indices - 1).astype(np.float32)

    inputs = [words, indices]
    native = opencl_compute._dispatch(opencl_compute._device(), _SOURCE, inputs, guard)
    api, major, minor = linking.CONTEXTS[target]
    driver = linking._Context(api, major, minor)
    assert driver.identity(api) == f"{api}-llvmpipe"
    assert driver.link(linking.SHADER_TYPES["compute"], source)["status"] == "linked"
    reads, _ = gles_compute._readbacks(
        moderngl.get_context(),
        source,
        [v.tobytes() for v in inputs],
        guard.tobytes(),
        [None],
    )
    ((data, changed),) = reads
    assert not changed
    actual = np.frombuffer(data, np.uint32)
    np.testing.assert_array_equal(
        actual[execution.THREADS :], guard[execution.THREADS :]
    )
    defined = ~np.isnan(expected)
    for result in (native, actual[: execution.THREADS]):
        assert result is not None
        np.testing.assert_array_equal(
            result[defined], expected.view(np.uint32)[defined]
        )
        assert np.isnan(result.view(np.float32)[~defined]).all()


if __name__ == "__main__":
    _run(sys.argv[1])
