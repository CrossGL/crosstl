"""Arrays, enumerations, overloads, written arguments, matrices and atomics in OpenCL C output."""

import pytest

from .opencl_check import translate

METAL = """#include <metal_stdlib>
using namespace metal;
"""


def _glsl(tmp_path, body, program=""):
    source = f"""#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B {{ float o[]; }};
{program}
void main() {{ uint i = gl_GlobalInvocationID.x; {body} }}
"""
    return translate(tmp_path, source, "probe.comp")


def _hlsl(tmp_path, body, program=""):
    source = f"""RWStructuredBuffer<float> o : register(u0);
RWStructuredBuffer<int> n : register(u1);
{program}
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{ uint i = id.x; {body} }}
"""
    return translate(tmp_path, source, "probe.hlsl")


def test_arrays_are_copied_by_element(tmp_path):
    code = _glsl(
        tmp_path, "float a[2] = float[2](1.0, 2.0); float b[2]; b = a; o[i] = b[1];"
    )
    assert (
        "for (int cgl_i0 = 0; cgl_i0 < 2; ++cgl_i0) { b[cgl_i0] = a[cgl_i0]; }" in code
    )


def test_a_returned_array_is_written_through_a_parameter(tmp_path):
    code = _glsl(
        tmp_path,
        "float a[2] = pair(o[i]); o[i] = a[1];",
        "float[2] pair(float x) { return float[2](x, x * 2.0); }",
    )
    assert "void pair(float x, float cgl_result[2])" in code
    assert "float a[2]; pair(b[i], a);" in code


def test_a_written_array_parameter_is_a_copy(tmp_path):
    code = _glsl(
        tmp_path,
        "float a[2] = float[2](1.0, 2.0); o[i] = total(a) + a[0];",
        "float total(float v[2]) { v[0] += 1.0; return v[0] + v[1]; }",
    )
    assert "float total(float v_value[2]) { float v[2];" in code
    assert "v[cgl_i0] = v_value[cgl_i0];" in code


def test_enumerations_are_integers(tmp_path):
    code = translate(
        tmp_path,
        METAL + """enum Mode : uint { Add = 1, Scale = 4 };
float apply(float x, Mode m) { return m == Scale ? x * 2.0f : x; }
kernel void probe(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = apply(o[i], Add); }
""",
        "probe.metal",
    )
    # The enumeration's type is unsigned, and so is each enumerator.
    assert "float apply(float x, uint m)" in code
    assert "__constant uint Mode_Scale = 4u;" in code
    assert "m == Mode_Scale" in code
    assert "apply(o[i], Mode_Add)" in code
    code = translate(
        tmp_path,
        METAL + """enum Mode { Add = 1, Scale = 4 };
float apply(float x, Mode m) { return m == Scale ? x * 2.0f : x; }
kernel void probe(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = apply(o[i], Add); }
""",
        "probe.metal",
    )
    assert "m == 4" in code
    assert "apply(o[i], 1)" in code


def test_each_overload_has_its_own_name(tmp_path):
    code = _glsl(
        tmp_path,
        "o[i] = f(1.0) + f(1);",
        "float f(float x) { return x; }\nfloat f(int x) { return 2.0; }",
    )
    assert "f(1.0f) + f_2(1)" in code


def test_vector_lanes_are_passed_to_written_parameters_through_temporaries(tmp_path):
    code = _glsl(
        tmp_path,
        "vec4 c = vec4(0.0); split(o[i], c.y, c.zw); o[i] = c.y + c.z;",
        "void split(float x, out float lo, inout vec2 hi) { lo = x; hi.x += x; }",
    )
    assert (
        "cgl_argument1 = c.zw, split(b[i], &cgl_argument0, &cgl_argument1), "
        "(c.y = cgl_argument0), (c.zw = cgl_argument1);" in code
    )


def test_glsl_vector_equality_is_one_truth_value(tmp_path):
    code = _glsl(
        tmp_path,
        "vec3 a = vec3(o[i]); o[i] = a == vec3(1.0) ? 1.0 : a != vec3(2.0) ? 2.0 : 3.0;",
    )
    assert "all((a == ((float3)(1.0f))))" in code
    assert "any((a != ((float3)(2.0f))))" in code


def test_a_compound_assignment_computes_in_the_wider_type(tmp_path):
    code = _hlsl(tmp_path, "int k = 3; k *= 1.5f; o[i] = k;")
    assert "k = ((int)((((float)(k)) * 1.5f)));" in code


def test_matrix_operations(tmp_path):
    code = _glsl(
        tmp_path,
        "mat3 m = mat3(o[i]); mat3 k = transpose(m) * 2.0; vec3 v = m * vec3(1.0); "
        "o[i] = (k * inverse(m))[1][2] + determinant(m) + v.x + (v * k).y;",
    )
    assert "typedef struct cgl_float3x3 { float3 c[3]; } cgl_float3x3;" in code
    assert "return m.c[0] * v.x + m.c[1] * v.y + m.c[2] * v.z;" in code
    assert "return (float3)(dot(v, m.c[0]), dot(v, m.c[1]), dot(v, m.c[2]));" in code


def test_hlsl_rows_are_columns_of_the_result(tmp_path):
    code = _hlsl(
        tmp_path,
        "o[i] = M[0][1];",
        "static const float2x2 M = {1, 2, 3, 4};",
    )
    assert (
        "M = ((cgl_float2x2){{(float2)(((float)(1)), ((float)(3))), (float2)(((float)(2)), ((float)(4)))}});"
        in code
    )
    assert "o[i] = M.c[1].s0;" in code


def test_a_program_constant_matrix_calls_no_function(tmp_path):
    code = _glsl(tmp_path, "o[i] = M[1].y;", "const mat2 M = mat2(2.0);")
    assert "((cgl_float2x2){{(float2)(2.0f, 0), (float2)(0, 2.0f)}})" in code
    assert "cgl_diagonal" not in code


@pytest.mark.parametrize(
    ("call", "text"),
    [
        (
            "InterlockedAdd(n[0], 3, old)",
            "old = atomic_fetch_add_explicit((volatile __global atomic_int*)&n[0], 3,",
        ),
        (
            "InterlockedMax(n[0], 3)",
            "atomic_fetch_max_explicit((volatile __global atomic_int*)&n[0], 3,",
        ),
        (
            "InterlockedCompareExchange(n[1], 1, 2, old)",
            "old = cgl_compare_swap_global_int((volatile __global atomic_int*)&n[1], 1, 2)",
        ),
    ],
)
def test_hlsl_atomics_store_the_old_value(tmp_path, call, text):
    assert text in _hlsl(tmp_path, f"int old = 0; {call}; o[i] = old;")


@pytest.mark.parametrize("expected", ("3", "want"))
def test_an_opencl_compare_exchange_returns_the_old_value(tmp_path, expected):
    code = translate(
        tmp_path,
        "__kernel void probe(__global int* cell, __global int* o) {\n"
        f"    int want = 3;\n    o[0] = atomic_cmpxchg(cell, {expected}, 20) + want;\n}}\n",
        "probe.cl",
    )
    assert (
        f"cgl_compare_swap_global_int((volatile __global atomic_int*)&cell[0], {expected}, 20)"
        in code
    )
    assert "atomic_compare_exchange_strong_explicit(" in code
    assert "return expected;" in code


def test_a_metal_compare_exchange_updates_the_expected_value(tmp_path):
    code = translate(
        tmp_path,
        METAL
        + """kernel void probe(device atomic_int* cell [[buffer(0)]], device int* o [[buffer(1)]]) {
  int want = 3;
  bool done = atomic_compare_exchange_weak_explicit(cell, &want, 20, memory_order_relaxed, memory_order_relaxed);
  o[0] = done ? want : 0;
}
""",
        "probe.metal",
    )
    assert (
        "bool stored = (old == (*expected)); (*expected) = old; return stored;" in code
    )
    assert (
        "cgl_compare_swap_global_int((volatile __global atomic_int*)&cell[0], want, 20), &want)"
        in code
    )


def test_workgroup_memory_the_host_sizes_is_a_kernel_argument(tmp_path):
    code = translate(
        tmp_path,
        METAL
        + """kernel void probe(device float* o [[buffer(0)]], threadgroup float* scratch [[threadgroup(0)]],
                  uint i [[thread_index_in_threadgroup]]) { scratch[i] = 1.0f; o[i] = scratch[i]; }
""",
        "probe.metal",
    )
    assert "__kernel void probe(__global float* o, __local float* scratch) {" in code


def test_hlsl_groupshared_memory_is_local(tmp_path):
    code = _hlsl(tmp_path, "cell = i; o[i] = cell;", "groupshared uint cell;")
    assert "__local uint cell;" in code


def test_a_bool_reaches_the_kernel_as_an_integer(tmp_path):
    code = translate(
        tmp_path,
        """shader Probe {
    compute {
        buffer float* o;
        uniform bool flag;
        void main() { o[0] = flag ? 1.0 : 0.0; }
    }
}
""",
        "probe.cgl",
    )
    assert "uint flag)" in code
    assert "(flag) != 0" in code


def test_a_compare_swap_helper_does_not_hide_a_source_function(tmp_path):
    code = translate(
        tmp_path,
        """shader Collision {
    int cgl_compare_swap_global_int(int x) { return x + 1; }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer int* cell;
        void main() {
            int old = atomicCompSwap(cell[0], 1, 2);
            cell[1] = cgl_compare_swap_global_int(old);
        }
    }
}
""",
        "probe.cgl",
    )
    assert "int cgl_compare_swap_global_int_(volatile __global atomic_int*" in code
    assert "cgl_compare_swap_global_int_((" in code
    assert "cgl_compare_swap_global_int(old)" in code
