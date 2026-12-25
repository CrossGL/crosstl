"""A variable named like a function that is called where the variable is visible."""

import pytest

import crosstl
from tools.coverage import validators

KERNELS = """#include <metal_stdlib>
using namespace metal;
kernel void clampk(device float* o [[buffer(0)]], constant float& min [[buffer(1)]], constant float& max [[buffer(2)]], uint i [[thread_position_in_grid]]) { o[i] = o[i] < min ? min : (o[i] > max ? max : o[i]); }
kernel void other(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { float max = o[i]; o[i] = metal::max(max, 1.0f) + metal::min(o[i], 2.0f); }
kernel void third(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { float s = 0; for (int abs = 0; abs < 3; abs++) { s += metal::abs(o[i + abs]); } o[i] = s; }
"""
LENGTH = """#version 450
layout(location = 0) in vec3 v;
layout(location = 0) out vec4 c;
void main() { float length = length(v); c = vec4(length); }
"""
_COMPILERS = {"wgsl": "naga", "slang": "slangc", "directx": "dxc"}


def _accepted(target, code, stage):
    if not validators.command(_COMPILERS[target]):
        pytest.skip(f"no compiler for {target}")
    result = validators.validate("hlsl" if target == "directx" else target, code, stage)
    assert result.accepted, result.log


@pytest.mark.parametrize("target", _COMPILERS)
def test_locals_and_arguments_named_like_functions(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(KERNELS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "float max_" in code or "var max_" in code
    # The counter of the loop, and the call beside it.
    assert "abs_1" in code and " abs(o" in code
    _accepted(target, code, "compute")


@pytest.mark.parametrize("target", _COMPILERS)
def test_a_glsl_variable_whose_initializer_calls_its_namesake(tmp_path, target):
    path = tmp_path / "k.frag"
    path.write_text(LENGTH)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    # WGSL declares the variable behind its initializer, as GLSL does.
    assert ("length_1" in code) == (target != "wgsl")
    _accepted(target, code, "fragment")


def test_metal_keeps_the_names_of_arguments(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(KERNELS)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "min [[buffer(1)]]" in code and "max [[buffer(2)]]" in code
