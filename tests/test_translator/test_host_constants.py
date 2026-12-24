"""Constants the host supplies, and the constants that follow them, on targets without a declaration for both."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.specialization_constants import (
    SpecializationConstantError,
)
from tools.coverage import validators

METAL = """#include <metal_stdlib>
using namespace metal;
constant uint tile [[function_constant(3)]];
constant bool fast [[function_constant(4)]];
constant uint twice = tile * 2;
constant float scale = fast ? 2.0f : float(twice);
float helper(float x) { return x * scale; }
float hidden(float x) { float scale = x; { uint twice = 1; scale += twice; } return scale + twice; }
kernel void probe(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  o[i] = helper(float(twice + tile)) + hidden(1.0f);
}
"""


def _translate(tmp_path, source, target, name="probe.metal"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _validates(target, code):
    if not validators.missing(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize(
    ("target", "uint"), [("cuda", "uint"), ("hip", "unsigned int")]
)
def test_the_host_writes_constant_memory(tmp_path, target, uint):
    code = _translate(tmp_path, METAL, target)
    assert f"__constant__ {uint} tile;" in code
    assert "__constant__ bool fast;" in code
    assert not re.search(r"^const .*(twice|scale)", code, re.M)
    assert code.count("(tile * 2)") == 3
    _validates(target, code)


def test_mojo_takes_the_constants_as_kernel_arguments(tmp_path):
    code = _translate(tmp_path, METAL, "mojo")
    assert (
        "def probe(o: UnsafePointer[Float32, MutAnyOrigin], tile: UInt32, fast: Bool)"
        in code
    )
    assert code.count("(tile * 2)") == 3
    _validates("mojo", code)


def test_rust_reads_the_constants_at_the_entry_point(tmp_path):
    code = _translate(tmp_path, METAL, "rust")
    assert "spec_constant(id = 3, default = 0))] tile: u32" in code
    assert "pub fn helper(x: f32, tile: u32, fast: bool)" in code
    _validates("rust", code)


def test_rust_constants_follow_a_default_value(tmp_path):
    code = _translate(
        tmp_path,
        """#version 460
layout(local_size_x = 1) in;
layout(constant_id = 2) const uint tile = 4;
const uint twice = tile * 2;
layout(std430, binding = 0) buffer B { float o[]; };
void main() { o[gl_GlobalInvocationID.x] = float(twice); }
""",
        "rust",
        "probe.comp",
    )
    assert "spec_constant(id = 2, default = 4))] tile: u32" in code
    assert "tile * 2" in code
    _validates("rust", code)


def test_an_array_that_follows_a_host_constant_is_refused(tmp_path):
    source = METAL.replace(
        "constant uint twice = tile * 2;",
        "constant uint twice = tile * 2; constant uint table[2] = {tile, 1};",
    ).replace("hidden(1.0f)", "table[i % 2]")
    with pytest.raises(SpecializationConstantError, match="table"):
        _translate(tmp_path, source, "cuda")


def test_metal_program_constants_are_mojo_constants(tmp_path):
    code = _translate(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
constant int fixed = 4;
constant float table[2] = {1.0f, 2.0f};
constant int more = fixed + 1;
kernel void probe(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = more + table[i % 2]; }
""",
        "mojo",
    )
    assert "comptime fixed: Int32 = 4" in code
    assert "comptime more: Int32 = (fixed + 1)" in code
    _validates("mojo", code)
