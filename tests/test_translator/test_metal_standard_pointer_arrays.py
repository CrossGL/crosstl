"""``array<device T*, N>`` in Metal functions, which means what ``device T* p[N]`` does."""

import re

import pytest

import crosstl
from crosstl.backend.Metal.crossgl_codegen.support import (
    MetalStageEntryArrayResourceError,
)
from tests.kernel_value_helpers import kernel_values

HEADER = """
#include <metal_stdlib>
using namespace metal;
struct Item { int a; int b; };
"""

LOCALS = """
kernel void k(device int* a [[buffer(0)]], device int* b [[buffer(1)]], device Item* c [[buffer(2)]],
              device int* o [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    array<device int*, 2> many = {a, b};
    const array<device int*, 2> later{b + 1, a + 2};
    array<device int*, 2> braced = {{b, a}};
    array<device Item*, 2> items;
    items[0] = c;
    items[1] = c + 1;
    later[1][4 + i] = 7;
    o[4 * i] = many[i & 1][i];
    o[4 * i + 1] = later[1 - (i & 1)][i];
    o[4 * i + 2] = braced[i & 1][i + 1];
    o[4 * i + 3] = items[i & 1]->a * 100 + items[1][0].b;
}
"""

PASSED = """
static int pick(thread const array<device int*, 2>& p, uint i) { return p[i & 1][i]; }
static void exchange(thread array<device int*, 2>& p) { device int* t = p[0]; p[0] = p[1]; p[1] = t; }
kernel void k(device int* a [[buffer(0)]], device int* b [[buffer(1)]], device int* o [[buffer(3)]],
              uint i [[thread_position_in_grid]]) {
    array<device int*, 2> many = {a, b};
    exchange(many);
    o[i] = pick(many, i);
}
"""

NESTED = """
kernel void k(constant int* n [[buffer(0)]], device int* o [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    array<array<constant int*, 2>, 2> g = {{ {{n, n + 1}}, {{n + 2, n + 3}} }};
    o[i] = g[i & 1][1][0];
}
"""

A = [10, 11, 12, 13, 0, 0, 0, 0]
B = [20, 21, 22, 23]
C = [1, 2, 3, 4]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_local_arrays_of_buffer_pointers_read_the_buffers(tmp_path, target):
    buffers = [("i", A), ("i", B), ("i", C), ("i", [0] * 8)]
    values = kernel_values(tmp_path, HEADER + LOCALS, target, buffers, 2)
    assert values[0] == [10, 11, 12, 13, 0, 0, 7, 7]
    assert values[3] == [10, 12, 21, 104, 21, 22, 12, 304]


def _metal(tmp_path, source):
    path = tmp_path / "k.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), "metal", format_output=False)
    return re.sub(r"\s*\*\s*", "* ", code)


def test_metal_output_declares_c_arrays(tmp_path):
    code = _metal(tmp_path, HEADER + LOCALS)
    assert "device int* many[2] = {a, b};" in code
    assert "device int* later[2] = {b + 1, a + 2};" in code
    assert "device int* braced[2] = {b, a};" in code


def test_an_array_of_pointers_is_passed_by_reference(tmp_path):
    code = _metal(tmp_path, HEADER + PASSED)
    assert "exchange(device int* p[2])" in code
    assert "pick(device int* p[2], uint i)" in code


def test_nested_arrays_lose_the_braces_of_the_library_type(tmp_path):
    code = _metal(tmp_path, HEADER + NESTED)
    assert "constant int* g[2][2] = {{n, n + 1}, {n + 2, n + 3}};" in code


@pytest.mark.parametrize("target", ["cgl", "directx", "opengl", "vulkan", "metal"])
@pytest.mark.parametrize(
    "parameter",
    [
        "array<device float*, 4> many [[buffer(0)]]",
        "device float* many[4] [[buffer(0)]]",
        "array<device float*, 4> many",
    ],
)
def test_an_array_of_pointers_is_no_buffer_argument(tmp_path, parameter, target):
    """Metal: type 'array<device float *, 4>' is not valid for attribute 'buffer'."""
    path = tmp_path / "k.metal"
    path.write_text(HEADER + f"""
kernel void k({parameter}, device float* o [[buffer(5)]], uint i [[thread_position_in_grid]]) {{
    o[i] = many[i & 3][i];
}}
""")
    with pytest.raises(MetalStageEntryArrayResourceError, match="argument buffer"):
        crosstl.translate(str(path), target)


def test_an_argument_buffer_holds_an_array_of_pointers(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(HEADER + """
struct Arguments { array<device float*, 4> many [[id(0)]]; };
kernel void k(constant Arguments& given [[buffer(0)]], device float* o [[buffer(5)]],
              uint i [[thread_position_in_grid]]) {
    o[i] = given.many[i & 3][i];
}
""")
    code = crosstl.translate(str(path), "directx", format_output=False)
    assert "RWStructuredBuffer<float> given_many[4]" in code


def test_the_metal_output_of_a_buffer_array_can_be_read_again(tmp_path):
    source = tmp_path / "a.hlsl"
    source.write_text("""
StructuredBuffer<float> inputs[3] : register(t0);
RWStructuredBuffer<float> results : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { results[id.x] = inputs[id.x % 3][id.x]; }
""")
    metal = tmp_path / "a.metal"
    metal.write_text(crosstl.translate(str(source), "metal"))
    code = crosstl.translate(str(metal), "directx", format_output=False)
    assert all(f"inputs_{index}[" in code for index in range(3))


def test_a_function_changes_its_own_copy_of_an_array_passed_by_value(tmp_path):
    """``array<T, N> p`` is a copy. ``device int* p[2]`` is a pointer to the caller's array."""
    code = _metal(
        tmp_path,
        HEADER + """
static int own(array<device int*, 2> p) { p[0] = p[1]; return p[0][0]; }
static int shared(device int* p[2]) { p[0] = p[1]; return p[0][0]; }
static int kept(array<device int*, 2> p) { p[0][3] = 1; return p[0][0]; }
kernel void k(device int* a [[buffer(0)]], device int* b [[buffer(1)]], device int* o [[buffer(3)]],
              uint i [[thread_position_in_grid]]) {
    array<device int*, 2> many = {a, b};
    device int* others[2] = {a, b};
    o[i] = own(many) + many[0][0] + kept(many) + shared(others) + others[0][0];
}
""",
    )
    copied = re.search(r"own\(device int\* (\w+)\[2\]\)", code)[1]
    assert f"device int* p[2] = {{{copied}[0], {copied}[1]}};" in code
    assert "shared(device int* p[2])" in code
    assert "kept(device int* p[2])" in code
