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


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo"])
def test_a_name_in_a_constant_is_not_the_name_of_a_local(tmp_path, target):
    """``scale`` reads the ``fast`` and the ``tile`` of the host, also where a function has its own."""
    code = _translate(
        tmp_path,
        METAL.replace(
            "kernel void",
            "float own(float tile) { int fast = 9; return scale + tile + float(fast); }\nkernel void",
        ).replace("+ hidden(1.0f)", "+ hidden(1.0f) + own(2.0f)"),
        target,
    )
    body = code[code.rindex("own(", 0, code.index("tile_1")) :]
    assert "tile_1" in body and "fast_1" in body and "(tile * " in body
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


INITIALIZED = """
struct Pair { float2 a; int n; };
constexpr int count = 3;
constexpr float scale = (float)(count * 2 + 1) * 0.5f;
__constant__ float2 scaled = {1.0f * scale, 2.0f * scale};
__constant__ float3 partial = {4.0f};
__constant__ Pair pair = {{1.0f, 2.0f}, 3};
__constant__ float4 table[2] = {{1, 2, 3, 4}, {5, 6, 7, 8}};
extern "C" __global__ void probe(float* o) {
    float2 v = {3.0f, 4.0f};
    Pair p = {{8.0f, 9.0f}, 3};
    v = {5.0f, 6.0f};
    o[0] = scaled.x + partial.y + pair.a.x + table[1].y + v.x + p.a.y;
}
"""


def test_opencl_vectors_and_structures_take_brace_lists(tmp_path):
    code = _translate(tmp_path, INITIALIZED, "opencl", "probe.cu")
    assert "v = ((float2)(5.0f, 6.0f));" in code
    assert "Pair p = ((Pair){((float2)(8.0f, 9.0f)), 3});" in code
    _validates("opencl", code)


VECTOR_TABLE = """
__constant float half_pi = M_PI_F / 2.0f;
__constant float2 directions[3] = {(float2)(1.0f, 0.5f) * half_pi, (float2)(1, 3) / (float2)(2, 2), -(float2)(4.0f)};
__constant int2 cells[2] = {(int2)(7, 9) / 2, (int2)(1, 2) + (int2)(3, 4)};
__kernel void probe(__global float* o) {
    int i = get_global_id(0);
    o[i] = directions[i % 3].y + (float)cells[i & 1].x;
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_table_of_computed_vectors_has_a_static_initializer(tmp_path, target):
    code = _translate(tmp_path, VECTOR_TABLE, target, "probe.cl")
    table = next(line for line in code.splitlines() if "directions[3] =" in line)
    assert "cgl_" not in table and "M_PI_F" not in code
    assert "(float(3) / float(2))" in table
    assert "{(7 / 2), (9 / 2)}" in code
    _validates(target, code)
