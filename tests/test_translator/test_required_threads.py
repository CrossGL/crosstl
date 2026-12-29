"""``[[required_threads_per_threadgroup(x, y, z)]]`` of Metal 4 fixes the threadgroup size of a function."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = """#include <metal_stdlib>
using namespace metal;
constant uint WIDTH = 4;
namespace sizes { constant int rows = 1; }
"""
BODY = """void k(device uint* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]],
       uint3 size [[threads_per_threadgroup]], uint3 g [[thread_position_in_grid]]) {
  o[g.x + g.y * 8] = i + size.x * 100 + size.y * 1000 + size.z * 10000;
}
"""
KERNELS = {
    "[[kernel, required_threads_per_threadgroup(WIDTH, 1 + sizes::rows, 1)]]": (4, 2),
    "[[required_threads_per_threadgroup(4, 2, 1), max_total_threads_per_threadgroup(8)]] kernel": (
        4,
        2,
    ),
    "[[required_threads_per_threadgroup(8)]] kernel": (8, 1),
}
SIZE_IN = {
    "directx": r"numthreads\((\d+), (\d+), (\d+)\)",
    "opengl": r"local_size_x = (\d+), local_size_y = (\d+), local_size_z = (\d+)",
    "vulkan": r"LocalSize (\d+) (\d+) (\d+)",
    "wgsl": r"@workgroup_size\((\d+), (\d+), (\d+)\)",
    "slang": r"numthreads\((\d+), (\d+), (\d+)\)",
    "opencl": r"reqd_work_group_size\((\d+), (\d+), (\d+)\)",
    "rust": r"threads\((\d+), (\d+), (\d+)\)",
    "metal": r"required_threads_per_threadgroup\((\d+), (\d+), (\d+)\)",
}


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("header", KERNELS)
def test_a_group_has_the_required_threads(tmp_path, target, header):
    x, y = KERNELS[header]
    source = f"{HEADER}{header}\n{BODY}"
    out = kernel_values(tmp_path, source, target, [("I", [0] * 16)], 1)[0]
    size = 10000 + y * 1000 + x * 100
    row = 8 if y == 2 else 0
    assert out[:x] == [size + i for i in range(x)]
    assert out[row : row + x] == [size + i + x * (y - 1) for i in range(x)]


@pytest.mark.parametrize("target", SIZE_IN)
def test_the_size_is_written(tmp_path, target):
    header = "[[kernel, required_threads_per_threadgroup(WIDTH, 2, 1)]]"
    code = _translate(tmp_path, f"{HEADER}{header}\n{BODY}", target)
    assert re.search(SIZE_IN[target], code).groups() == ("4", "2", "1")


def test_a_template_and_a_function_constant(tmp_path):
    source = f"""{HEADER}
constant uint chosen [[function_constant(0)]];
template <int N> [[kernel, required_threads_per_threadgroup(N * 2, 1, 1)]]
void t(device uint* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {{ o[i] = N; }}
template [[host_name("t3")]] kernel void t<3>(device uint* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]);
[[kernel, required_threads_per_threadgroup(chosen, 1, 1)]]
void c(device uint* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {{ o[i] = i; }}
"""
    code = _translate(tmp_path, source, "slang")
    assert "[numthreads(6, 1, 1)]" in code
    # The host sets the size of the other kernel, as it sets the function constant in Metal.
    assert "[numthreads(CROSSGL_WORKGROUP_SIZE_X, " in code


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang", "metal"])
def test_a_mesh_function(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; };
struct P { float c [[flat]]; };
using M = metal::mesh<V, P, 3, 1, topology::triangle>;
[[mesh, required_threads_per_threadgroup(3, 1, 1)]] void m(M out, uint i [[thread_index_in_threadgroup]]) {
  out.set_primitive_count(1); V v; v.p = float4(i); out.set_vertex(i, v); out.set_index(i, i);
}
"""
    code = _translate(tmp_path, source, target)
    assert re.search(SIZE_IN[target], code).groups() == ("3", "1", "1")
    assert "[workgroup_size" not in code
    assert "max_total" not in code
