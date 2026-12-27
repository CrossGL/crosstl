"""The integer limits of C and Metal, and the floating-point constants in WGSL and Slang output."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Args { int T; };
template <typename T> T twice(T v) { return v + v; }
kernel void k(device float* out [[buffer(0)]], constant Args& args [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    float r = max(-INFINITY, out[i]);
    out[i] = isnan(r) ? NAN : r + M_PI_F + FLT_MAX + float(args.T);
    int low = INT_MIN;
    int high = INT_MAX;
    uint all = UINT_MAX;
    out[i + 1] = float(low) + float(high) + float(all) + float(UCHAR_MAX + CHAR_BIT);
}
"""
COMPILERS = {
    "wgsl": lambda path: ["naga", path],
    "slang": lambda path: ["slangc", path, "-target", "spirv", "-o", path + ".spv"],
}


@pytest.fixture(params=["wgsl", "slang", "vulkan", "opengl", "directx", "metal"])
def target(request):
    return request.param


def _translate(tmp_path, source, target):
    path = tmp_path / "in.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def test_predefined_constants_are_values(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    assert "INT_MAX" not in code and "CHAR_BIT" not in code
    assert "2147483647" in code and "4294967295" in code
    if target in COMPILERS:
        assert "INFINITY" not in code and "FLT_MAX" not in code
        output = tmp_path / f"out.{target}"
        output.write_text(code, encoding="utf-8")
        command = COMPILERS[target](str(output))
        if shutil.which(command[0]):
            result = subprocess.run(command, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr


def test_a_name_the_program_declares_keeps_its_meaning(tmp_path, target):
    source = SOURCE.replace(
        "    int high = INT_MAX;", "    int INT_MAX = 7;\n    int high = INT_MAX;"
    )
    code = _translate(tmp_path, source, target)
    assert "high = 7" not in code
    assert target == "vulkan" or "INT_MAX" in code


def test_an_unresolved_type_parameter_is_still_refused(tmp_path):
    source = "shader S { generic<T> T zero() { return T(0); } compute { void main() { let a = zero(); } } }"
    path = tmp_path / "in.cgl"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError):
        crosstl.translate(str(path), "slang", format_output=False)


MATHEMATICAL = """extern "C" __global__ void k(float* o) {
    o[0] = o[1] * float(M_PI / 2);
    o[2] = o[1] * (float)M_SQRT2;
}
"""


@pytest.mark.parametrize("language", ["cuda", "hip", "mojo", "opencl", "rust", "wgsl"])
@pytest.mark.parametrize(
    "suffix,source",
    [
        (".cu", MATHEMATICAL),
        (
            ".cl",
            "__kernel void k(__global float *o) { o[0] = M_PI_F + M_SQRT2_F; o[1] = FLT_MAX; o[2] = INFINITY; }",
        ),
    ],
)
def test_the_mathematical_constants_of_c_have_values(
    tmp_path, language, suffix, source
):
    path = tmp_path / f"in{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), language, format_output=False)
    assert "3.14159265" in code or "M_PI /" in code
    if suffix == ".cl":
        assert "M_PI_F" not in code and "M_SQRT2_F" not in code
    if not validators.missing(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log
