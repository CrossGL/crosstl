"""WGSL storage buffers that hold one value: a structure, a sized array, a scalar, a vector or an atomic.

The importer took runtime-sized arrays only, so the usual ``struct Particles { particles: array<Particle> }`` buffer
was refused. Each one is now a block of std430 layout, and the CrossGL compiles for every target.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCE = """struct Item { position: vec3<f32>, weight: f32 }
struct Items { count: atomic<u32>, scale: vec4<f32>, items: array<Item> }
struct Params { factor: f32, turn: mat3x3<f32> }
@group(0) @binding(0) var<storage, read_write> output: Items;
@group(0) @binding(1) var<storage> params: Params;
@group(0) @binding(2) var<storage, read_write> sums: array<u32, 4>;
@group(0) @binding(3) var<storage, read_write> total: atomic<u32>;
@group(0) @binding(4) var<storage, read_write> input: Items;
@group(0) @binding(5) var<storage, read_write> copied: Params;
@group(0) @binding(6) var<storage> size: vec2u;
fn factor(p: Params) -> f32 { return p.factor; }
@compute @workgroup_size(1) fn main() {
    let whole = params;
    copied = whole;
    let item = &output.items[1];
    (*item).weight = factor(whole) * params.turn[1][2];
    sums[2] = atomicAdd(&total, size.y);
    output.items[0] = input.items[1];
}
"""


def _write(tmp_path, source, backend):
    path = tmp_path / "shader.wgsl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_a_structure_that_ends_in_an_array_is_the_block(tmp_path):
    code = _write(tmp_path, SOURCE, "cgl")
    assert "Items output_ @glsl_buffer_block(std430) @set(0) @binding(0);" in code
    # A second buffer of the type has a block of its own: GLSL allows one buffer per block name.
    assert re.search(
        r"struct input_block \{\s*uint count;\s*vec4 scale;\s*Item items\[\];", code
    )
    assert "output_.items[0] = input_.items[1];" in code


def test_other_values_are_the_member_of_a_block(tmp_path):
    code = _write(tmp_path, SOURCE, "cgl")
    assert re.search(r"struct params_block \{\s*Params params_value;\s*\}", code)
    assert "@set(0) @binding(1) @readonly;" in code
    assert "uint sums_value[4];" in code
    assert "Params whole = params.params_value;" in code
    assert "copied.copied_value = whole;" in code
    assert (
        "sums.sums_value[2] = atomicAdd(total.total_value, size.size_value.y);" in code
    )


COMPILERS = {
    "wgsl": ("naga", "out.wgsl"),
    "opengl": ("glslangValidator", "out.comp"),
    "directx": ("dxc", "-T", "cs_6_0", "-E", "CSMain", "out.hlsl"),
    "slang": ("slangc", "out.slang", "-target", "spirv", "-o", "out.spv"),
    "vulkan": ("spirv-as", "out.spvasm", "-o", "out.spv"),
}


@pytest.mark.parametrize("target", [*COMPILERS, "metal"])
def test_every_target_takes_the_blocks(tmp_path, target):
    code = _write(tmp_path, SOURCE, target)
    command = COMPILERS.get(target)
    if command is None or shutil.which(command[0]) is None:
        return
    name = next(argument for argument in command[1:] if argument.startswith("out."))
    (tmp_path / name).write_text(code, encoding="utf-8")
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr + code


def test_length_of_the_last_member(tmp_path):
    source = SOURCE.replace("size.y", "arrayLength(&output.items)")
    assert "uint(output_.items.length())" in _write(tmp_path, source, "cgl")
    assert "arrayLength(&output_.items)" in _write(tmp_path, source, "wgsl")
