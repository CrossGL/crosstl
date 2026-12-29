"""Only an exact scalar setter can replace an overloaded call on a shared output."""

import pytest

import crosstl
from crosstl.backend.CUDA.reference_parameters import ReferenceParameterError
from tests.kernel_value_helpers import kernel_values

STORES = """
static __device__ int shifted(float x) {
    __syncthreads();
    return (int)x + 7;
}
static __device__ void store(int& dst, float src) { dst = shifted(src); }
static __device__ void store(float& dst, float src) { dst = src + 0.25f; }
"""
CALL = """
__global__ void eval(int* ip, float* fp) {
    int i = 1;
    float x = 3.75f;
    store(ip[(size_t)i * 2 + 1], x);
}
"""
BOTH = CALL.replace(
    "store(ip[(size_t)i * 2 + 1], x);",
    "store(ip[(size_t)i * 2 + 1], x); store(fp[(size_t)i * 2 + 1], x);",
)
HALVES = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>
static __device__ float adjust(float x) { __syncthreads(); return x + 1.0f; }
static __device__ void save(half& dst, float src) { dst = __float2half_rn(adjust(src)); }
static __device__ void save(__nv_bfloat16& dst, float src) { dst = __float2bfloat16(src); }
__global__ void eval(float* out) {
    __shared__ half a[8];
    __shared__ nv_bfloat16 b[8];
    int row = 2;
    float v = 1.5f;
    save(a[(size_t)row * 2 + 1], v);
    save(b[(size_t)row * 2 + 1], v);
    out[0] = __half2float(a[5]);
    out[1] = __bfloat162float(b[5]);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_synchronizing_store_writes_each_destination_once(tmp_path, suffix):
    path = tmp_path / f"store{suffix}"
    path.write_text(STORES + BOTH)
    kernel = crosstl.translate(str(path), backend="cgl", format_output=False).split(
        "@compute"
    )[-1]
    assert "store(" not in kernel
    assert kernel.count("ip[") == kernel.count("fp[") == kernel.count("shifted(") == 1


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl"])
def test_typed_stores_preserve_adjacent_elements(tmp_path, suffix, target):
    ints, floats = kernel_values(
        tmp_path,
        STORES + BOTH,
        target,
        [("i", [1, 2, 3, 4, 5]), ("f", [5.0, 6.0, 7.0, 8.0, 9.0])],
        1,
        suffix=suffix,
    )
    assert list(ints) == [1, 2, 3, 10, 5]
    assert list(floats) == [5.0, 6.0, 7.0, 4.0, 9.0]


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl"])
def test_half_and_bfloat16_destinations_keep_their_own_conversions(tmp_path, target):
    (values,) = kernel_values(
        tmp_path, HALVES, target, [("f", [0.0, 0.0, 21.0, 33.0])], 1, suffix=".cu"
    )
    assert list(values) == [2.5, 1.5, 21.0, 33.0]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "source",
    [
        STORES + CALL.replace("(size_t)i", "(size_t)i++"),
        STORES + CALL.replace("(size_t)i", "(size_t)shifted(x)"),
        STORES + CALL.replace("(size_t)i", "(volatile size_t)i"),
        STORES + CALL.replace("(size_t)i", "(int&)i"),
        STORES + CALL.replace("(size_t)i", "(size_t)missing"),
        STORES + CALL.replace("(size_t)i", "i").replace("int i =", "volatile int i ="),
        STORES + CALL.replace("int i =", "int** escaped = &ip; int i ="),
        STORES
        + CALL.replace("int i =", "int*& alias = ip; int** escaped = &alias; int i ="),
        STORES
        + CALL.replace("int* ip", "int ip[8]").replace(
            "int i =", "int** escaped = &ip; int i ="
        ),
        STORES + CALL.replace("int* ip", "int** ip").replace("ip[", "ip[0]["),
        STORES + CALL.replace("float x =", "volatile float x ="),
        STORES + CALL.replace("], x);", "], missing);"),
        "using half = int;\n"
        + STORES.replace("store(int&", "store(half&")
        + CALL.replace("int* ip", "half* ip"),
        STORES + CALL.replace("], x);", "], x + 1.0f);"),
        STORES + CALL.replace("float x", "double x"),
        STORES + CALL.replace("int i = 1;", "int shifted = 9; int i = 1;"),
        STORES + CALL.replace("int* ip", "volatile int* ip"),
        STORES.replace("dst = shifted(src)", "dst = shifted(src) + dst") + CALL,
        STORES.replace("dst = shifted(src)", "dst += shifted(src)") + CALL,
        STORES.replace("float& dst, float src", "float& dst, double src") + CALL,
        STORES.replace(
            "static __device__ void store(float& dst",
            "template<class T> static __device__ void store(T& dst",
        )
        + CALL,
    ],
)
def test_uncertain_overloads_and_unstable_arguments_still_fail(
    tmp_path, suffix, source
):
    path = tmp_path / f"store{suffix}"
    path.write_text(source)
    with pytest.raises(ReferenceParameterError, match="argument 1 of 'store'"):
        crosstl.translate(str(path), backend="cgl", format_output=False)
