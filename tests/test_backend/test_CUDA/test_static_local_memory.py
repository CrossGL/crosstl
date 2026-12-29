"""``static`` device variables declared inside CUDA and HIP functions."""

import re

import pytest

import crosstl
from tools.coverage import validators

HIP_INCLUDE = "#include <hip/hip_runtime.h>\n"

SHARED_COUNTERS = """
__device__ int bump(int by) { static __device__ int hits; return atomicAdd(&hits, by); }
__device__ int other(int by) { static __device__ int hits; hits += by; return hits; }
extern "C" __global__ void k(int* out) {
    static __device__ int total[2];
    int i = threadIdx.x;
    atomicAdd(&total[i & 1], 1);
    out[i] = bump(2) + other(i);
}
"""

CONSTANT_TABLE = """
extern "C" __global__ void first(float* out) {
    static __constant__ float t[] = {1.0f, 2.0f, 3.0f, 4.0f};
    static __constant__ int zeros[2];
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = t[i % 4] + zeros[i % 2];
}
extern "C" __global__ void second(const float* in, float* out) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = in[i];
}
"""

REDECLARED = """
extern "C" __global__ void k(int* out) {
    { static __device__ int hits; out[0] = hits; }
    { int hits = 3; out[1] = hits; }
}
"""

IN_A_TEMPLATE = """
template <typename T> __device__ T last(T value) {
    static __device__ T kept;
    T before = kept;
    kept = value;
    return before;
}
extern "C" __global__ void k(int* out, float* f) { out[0] = last<int>(1); f[0] = last<float>(2.0f); }
"""


@pytest.fixture(params=["cu", "hip"])
def translate(request, tmp_path):
    def run(source, target="cgl"):
        path = tmp_path / f"kernel.{request.param}"
        path.write_text((HIP_INCLUDE if request.param == "hip" else "") + source)
        return crosstl.translate(str(path), backend=target, format_output=False)

    return run


def compiles(name, code):
    if not validators.available(name):
        return
    verdict = validators.validate(name, code, "compute")
    assert verdict.accepted, verdict.log


def test_a_static_device_variable_is_one_variable_of_the_program(translate):
    code = translate(SHARED_COUNTERS)
    assert "var<storage, read_write> bump_hits: i32;" in code
    assert "var<storage, read_write> other_hits: i32;" in code
    assert "var<storage, read_write> total: array<i32, 2>;" in code
    assert "atomicAdd(bump_hits, by)" in code
    assert "other_hits += by;" in code
    assert "var hits" not in code


@pytest.mark.parametrize("target", ["glsl", "hlsl", "metal", "wgsl", "cuda", "hip"])
def test_every_invocation_shares_it_in_the_output(translate, target):
    code = translate(SHARED_COUNTERS, target)
    assert code.count("int hits;") == 0
    if target != "metal":
        compiles(target, code)


def test_a_static_constant_is_a_constant_of_its_function(translate):
    code = translate(CONSTANT_TABLE)
    assert "let t: array<f32, 4> = {1.0f, 2.0f, 3.0f, 4.0f};" in code
    assert "let zeros: array<i32, 2> = {0, 0};" in code
    assert "var<uniform>" not in code
    assert code.count("@binding(0)") == 2
    assert code.count("@binding(1)") == 1


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_the_constant_compiles_as_cuda_and_hip(translate, target):
    code = translate(CONSTANT_TABLE, target)
    assert "__constant__" not in code
    compiles(target, code)


@pytest.mark.parametrize(
    "source, message",
    [
        (REDECLARED, "declared more than once"),
        (IN_A_TEMPLATE, "one variable for each instance"),
    ],
)
def test_a_declaration_without_one_storage_is_refused(translate, source, message):
    with pytest.raises(Exception, match=message) as refused:
        translate(source)
    assert getattr(refused.value, "code", None)


HOST_FILLED_TABLE = """
#include <cuda_runtime.h>
__device__ float lut[4];
__global__ void k(float* values) {
    int i = threadIdx.x;
    values[i] = lut[i % 4];
}
"""


def test_the_host_can_fill_a_device_array_of_the_program(translate):
    assert "var<storage, read_write> lut: array<f32, 4>;" in translate(
        HOST_FILLED_TABLE
    )
    code = translate(HOST_FILLED_TABLE, "metal")
    assert "device float" in code and "lut [[buffer(" in code.replace("(&lut)", "lut")
    assert "constant float lut" not in code


def in_a_kernel(body):
    return f'extern "C" __global__ void k(int* out) {{ {body} }}'


@pytest.mark.parametrize(
    "body",
    [
        "static int hits = 3; out[0] = hits++;",
        "static int hits = 3; --hits; out[0] = hits;",
        "static int hits = 3; hits += out[1]; out[0] = hits;",
        "static int hits; out[0] = hits;",
        "static int hits = 3; atomicAdd(&hits, 1);",
        "static int hits = 3; int& all = hits; all = 4;",
        "static int hits = 3; int* all = &hits; *all = 4;",
        "static int hits[2] = {3, 4}; hits[out[1]] = 5;",
        "static int hits[2] = {3, 4}; *(hits + 1) = 5;",
        "static int hits[2] = {3, 4}; int* all = hits; all[0] = 5;",
        "static int hits[2] = {3, 4}; int* all; all = hits + 1; all[0] = 5;",
        "static int hits = 3; auto add = [&](int by) { hits += by; }; add(2);",
        "if (out[1]) { static int hits = 3; hits++; }",
    ],
)
def test_a_static_variable_without_a_memory_space_is_a_device_variable(translate, body):
    """A static variable of device code is in ``__device__`` memory when it names no memory space."""
    code = translate(in_a_kernel(body))
    assert code == translate(
        in_a_kernel(body.replace("static int", "static __device__ int"))
    )
    assert re.search(r"var<(device|storage, read_write)> (k_)?hits: ", code)


@pytest.mark.parametrize(
    "body",
    [
        "static int step = 3; out[0] = step + out[1];",
        "static int step[2] = {3, 4}; out[0] = step[out[1]];",
        "static const int step = 3; out[0] = step;",
        "static const int step[2] = {3, 4}; out[0] = step[out[1]];",
        "static constexpr int step = 3; out[0] = max(step, out[1]);",
    ],
)
def test_a_static_variable_that_is_only_read_stays_in_its_function(translate, body):
    code = translate(in_a_kernel(body))
    assert not re.search(r"var<.*> step", code)
    assert re.search(r"(var|let) step: ", code)
    assert "step" in translate(in_a_kernel(body), "metal")


def test_functions_with_equal_names_for_their_static_variables_keep_them_apart(
    translate,
):
    code = translate("""
__device__ int first() { static int hits = 0; return ++hits; }
__device__ int second() { static int hits = 5; return ++hits; }
extern "C" __global__ void k(int* out) { out[0] = first() + second(); }
""")
    assert "var<device> first_hits: i32 = 0;" in code
    assert "var<device> second_hits: i32 = 5;" in code


def test_a_static_variable_of_a_host_function_is_no_device_variable(translate):
    code = translate("""
extern "C" __global__ void k(int* out) { out[0] = 1; }
int runs() { static int count = 0; return ++count; }
""")
    assert not re.search(r"var<.*> count", code)


def test_metal_refuses_a_counter_it_has_no_memory_for(translate):
    with pytest.raises(Exception, match="one object shared by every invocation"):
        translate(in_a_kernel("static int hits = 3; out[0] = hits++;"), "metal")
