"""Pointers to a place inside one buffer of a Metal argument buffer, as PyTorch's optimizers keep them."""

import re
import shutil

import pytest

import crosstl
from tests.test_translator.test_metal_argument_buffers import (
    _validate_glsl,
    _validate_hlsl,
    _validate_spirv,
)

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Args {
  metal::array<device float*, 4> params [[id(0)]];
  metal::array<device float*, 4> grads [[id(4)]];
};
static void update(device float& value, device float& grad, constant float& rate) {
  value -= rate * grad;
  grad = 0.0f;
}
static void clear(device float* value) { value[1] = 0.0f; }
[[max_total_threads_per_threadgroup(64)]]
kernel void step(device Args& args [[buffer(0)]], constant float& rate [[buffer(1)]],
                 constant uint* which [[buffer(2)]], uint i [[thread_position_in_grid]],
                 uint g [[threadgroup_position_in_grid]]) {
  const uint t = which[g];
  auto param = args.params[t] + 2u * g;
  auto grad = args.grads[t] + 8 - g;
  %s
}
"""
USES = {
    "element": ("param[i] -= grad[i + 1];", ["param_start + i", "grad_start + (i + 1"]),
    "dereference": ("*param = *(grad + i - 1);", ["param_start", "grad_start + i"]),
    "reference": (
        "update(*(param + i), grad[i], rate);",
        ["param_start + i", "grad_start + i"],
    ),
    "pointer": ("clear(param); clear(grad + i);", ["param_start", "grad_start + i"]),
    "nested": ("param[uint(grad[i])] = 1.0f;", ["param_start + ", "grad_start + i"]),
    "argument": ("clear(args.params[t] + i);", []),
}


def _translate(tmp_path, body, target):
    path = tmp_path / "step.metal"
    path.write_text(KERNEL % body)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan"))
def test_a_place_inside_a_buffer_is_an_index(tmp_path, use, target):
    body, indices = USES[use]
    code = _translate(tmp_path, body, target)
    if target == "vulkan":
        _validate_spirv(tmp_path, code)
        return
    plain = re.sub(r"[()\s]", "", code)
    for index in indices:
        assert re.sub(r"[()\s]", "", index) in plain, code
    if target == "opengl":
        sizes = "".join(f"\n#define CROSSGL_WORKGROUP_SIZE_{a} 4" for a in "XYZ")
        code = re.sub(r"(#version.*)", lambda m: m[1] + sizes, code, count=1)
        _validate_glsl(tmp_path, code, "comp")
    elif shutil.which("dxc"):
        sizes = [f"-DCROSSGL_WORKGROUP_SIZE_{axis}=4" for axis in "XYZ"]
        _validate_hlsl(tmp_path, code, "cs_6_2", "CSMain", *sizes)


def test_a_pointer_that_moves_is_left(tmp_path):
    code = _translate(tmp_path, "param += i; *param = 1.0f;", "directx")
    assert "param_start" not in code
    assert re.search(r"param_offset \+= ", code), code
