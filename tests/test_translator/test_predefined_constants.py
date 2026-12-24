"""The integer limits of C and Metal, and the floating-point constants in WGSL and Slang output."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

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
