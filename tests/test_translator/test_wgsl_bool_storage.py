"""``bool`` values of storage buffers in WGSL output, which WGSL cannot share with the host."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.bool_storage import BoolStorageError

METAL = """#include <metal_stdlib>
using namespace metal;
kernel void k(%s, uint i [[thread_position_in_grid]]) { %s }"""

GLSL = """#version 450
layout(local_size_x = 1) in;
struct Item { bool on; bvec2 both; float weight; };
layout(std430, binding = 0) buffer Flags { bool first; bool flags[]; };
layout(std430, binding = 1) buffer Items { Item items[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    Item item = items[i];
    item.on = !items[i + 1].on;
    item.both = bvec2(first, item.on);
    items[i] = item;
    items[i + 2].both.y = flags[i];
    flags[i] = item.both.x && flags[i + 1];
}"""


def _translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), "wgsl", format_output=False)
    if shutil.which("naga"):
        output = tmp_path / "out.wgsl"
        output.write_text(code, encoding="utf-8")
        result = subprocess.run(["naga", str(output)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr + code
    return code


def test_buffer_of_flags(tmp_path):
    code = _translate(
        tmp_path,
        "in.metal",
        METAL
        % (
            "device bool* a [[buffer(0)]], device const bool* b [[buffer(1)]]",
            "a[i] = b[i] && i > 2; if (!a[i + 1]) a[i + 2] = true;",
        ),
    )
    assert "var<storage, read_write> a: array<u32>;" in code
    assert "a[i] = u32(((b[i] != 0u) && (i > 2)));" in code
    assert "if (!(a[(i + 1)] != 0u))" in code


def test_flags_in_numeric_places(tmp_path):
    code = _translate(
        tmp_path,
        "in.metal",
        METAL
        % (
            "device const bool* b [[buffer(0)]], device uint* u [[buffer(1)]], device float* f [[buffer(2)]]",
            "u[i] = b[i]; f[i] = b[i]; u[i + 1] = i != 3; int n = b[i] + 1; u[i + 2] = n; float x = i < 2; f[1] = x;",
        ),
    )
    assert "u[i] = u32((b[i] != 0u));" in code
    assert "f[i] = f32((b[i] != 0u));" in code
    assert "u[(i + 1)] = u32((i != 3));" in code


def test_single_flag_argument_is_one_byte(tmp_path):
    code = _translate(
        tmp_path,
        "in.metal",
        METAL
        % (
            "constant bool& on [[buffer(0)]], device float* o [[buffer(1)]]",
            "if (on) o[i] = 1;",
        ),
    )
    assert "var<uniform> on: u32;" in code
    assert "((on & 255u) != 0u)" in code


def test_flags_in_structures(tmp_path):
    code = _translate(tmp_path, "in.comp", GLSL)
    assert "bool" not in code.split("fn ")[0]
    assert "both: vec2<u32>" in code


def test_a_long_array_of_flags_is_refused(tmp_path):
    source = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Flags { bool flags[400]; int o; };
void main() { bool copy[400] = flags; o = copy[gl_GlobalInvocationID.x] ? 1 : 2; }"""
    with pytest.raises(BoolStorageError, match="one by one"):
        _translate(tmp_path, "in.comp", source)


def test_masked_unsigned_values_become_signed(tmp_path):
    source = """shader M { compute { buffer int* o; int f(int i) { return i + 1; } void main() {
        uint l = gl_LocalInvocationIndex; o[0] = f(l & 3); int k = 7 & l; o[1] = l | 4; o[2] = k; } } }"""
    code = _translate(tmp_path, "in.cgl", source)
    assert "f(i32((l & 3)))" in code
    assert "var k: i32 = i32((7 & l));" in code
