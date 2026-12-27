"""CUDA and HIP input read as the compiler's device pass, without the helpers no kernel uses.

NVCC defines ``__CUDA_ARCH__`` (and hipcc ``__HIP_DEVICE_COMPILE__``) while it compiles device code, so a source
selects its device code and its per-architecture kernels with them. The importers left them undefined, so they read
the host branch: ``#if __CUDA_ARCH__ >= 530`` dropped every half kernel and ``#if __CUDA_ARCH__ < 600`` kept
host-pass shims. They now define the compiler's device-pass macros, and they drop the inline, internal and
template functions that no kernel reaches, which C++ never emits, so a helper over a type no target has does not
make a target refuse the program.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.HIP.HipLexer import HipLexer

SOURCES = ("cuda", "hip")
SUFFIX = {"cuda": "cu", "hip": "hip"}


def _cuda_values(code, **options):
    return [value for _, value in CudaLexer(code, **options).tokenize()]


def _hip_values(code, **options):
    return [token.value for token in HipLexer(code, **options).tokenize()]


def _import(tmp_path, source, code):
    path = tmp_path / f"kernel.{SUFFIX[source]}"
    path.write_text(code)
    return crosstl.translate(str(path), backend="cgl", format_output=False)


def _translate(tmp_path, source, code, backend):
    path = tmp_path / f"kernel.{SUFFIX[source]}"
    path.write_text(code)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile(tmp_path, code, backend):
    """Compile ``code`` with the target's own compiler when it is installed."""
    if backend == "cuda" and shutil.which("nvcc"):
        (tmp_path / "out.cu").write_text(code)
        command = [shutil.which("nvcc"), "-std=c++17", "-arch=sm_80", "-c", "out.cu"]
    elif backend == "hip" and shutil.which("hipcc"):
        (tmp_path / "out.hip").write_text(code)
        command = [
            shutil.which("hipcc"),
            "-std=c++17",
            "--offload-arch=gfx1100",
            "-c",
            "out.hip",
        ]
    elif backend == "metal" and shutil.which("xcrun"):
        (tmp_path / "out.metal").write_text(code)
        command = ["xcrun", "-sdk", "macosx", "metal", "-c", "out.metal"]
    else:
        return
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-2000:]


ARCH_BRANCHES = """
#ifdef __CUDA_ARCH__
int device_pass;
#else
int host_pass;
#endif
#if __CUDA_ARCH__ >= 800
int sm80_code;
#endif
#if __CUDA_ARCH__ >= 900
int sm90_code;
#endif
#if __CUDA_ARCH__ < 600
int pre_pascal_shim;
#endif
#if defined(__CUDACC__) && defined(__NVCC__)
int nvcc_code;
#endif
#if __CUDACC_VER_MAJOR__ >= 12 && CUDART_VERSION >= 12000
int cuda12_code;
#endif
"""


def test_cuda_import_reads_the_sm80_device_pass():
    values = _cuda_values(ARCH_BRANCHES)

    assert {"device_pass", "sm80_code", "nvcc_code", "cuda12_code"} <= set(values)
    assert not {"host_pass", "sm90_code", "pre_pascal_shim"} & set(values)


def test_cuda_defines_override_the_device_pass_architecture():
    values = _cuda_values(ARCH_BRANCHES, defines={"__CUDA_ARCH__": "520"})

    assert {"device_pass", "pre_pascal_shim", "nvcc_code"} <= set(values)
    assert not {"sm80_code", "sm90_code"} & set(values)


def test_cuda_platform_defines_keep_the_device_pass():
    values = _cuda_values(ARCH_BRANCHES, defines={"_WIN32": "1"})

    assert {"device_pass", "sm80_code"} <= set(values)


def test_hip_import_reads_the_device_pass():
    values = _hip_values("""
        #if __HIP_DEVICE_COMPILE__
        int device_pass;
        #else
        int host_pass;
        #endif
        #if defined(__HIPCC__) && defined(__HIP__)
        int hipcc_code;
        #endif
        #ifdef __CUDA_ARCH__
        int cuda_arch_code;
        #endif
    """)

    assert {"device_pass", "hipcc_code"} <= set(values)
    assert not {"host_pass", "cuda_arch_code"} & set(values)


HALF_KERNELS = """
#include <cuda_fp16.h>
#if __CUDA_ARCH__ >= 530
extern "C" __global__ void scale_f16(__half* v) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    v[i] = __hmul(v[i], __float2half(2.0f));
}
#endif
extern "C" __global__ void scale_f32(float* v) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    v[i] = v[i] * 2.0f;
}
"""


def test_architecture_guarded_kernels_are_imported(tmp_path):
    crossgl = _import(tmp_path, "cuda", HALF_KERNELS)

    assert "fn scale_f16(" in crossgl
    assert "fn scale_f32(" in crossgl


HELPERS = """
#include <stdint.h>
struct opaque_t { unsigned char x; };
__device__ __forceinline__ bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) % 16) == 0;
}
__device__ __forceinline__ opaque_t opaque_twice(opaque_t a) { return a; }
template <typename T> __device__ T unused_template(T x) { return x + T(1); }
static __device__ float twice(float x) { return 2.0f * x; }
__device__ inline float scaled(float x) { return twice(x) + 1.0f; }
template <typename T> __device__ __forceinline__ T tri(T x) { return x * T(3); }
__device__ inline float overload(float x) { return x; }
__device__ inline int overload(int x) { return x + 1; }
__device__ float exported(float x) { return x - 1.0f; }
extern "C" __global__ void k(float* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = scaled(in[i]) + tri<float>(in[i]) + overload(in[i]);
    }
}
"""


@pytest.mark.parametrize("source", SOURCES)
def test_helpers_no_kernel_reaches_are_dropped(tmp_path, source):
    code = HELPERS
    if source == "hip":
        code = "#include <hip/hip_runtime.h>\n" + code
    crossgl = _import(tmp_path, source, code)

    for kept in ("twice(", "scaled(", "tri(", "exported("):
        assert kept in crossgl, kept
    assert crossgl.count("overload(") == 3  # both overloads stay, and the call
    for dropped in ("aligned16", "opaque_twice", "unused_template"):
        assert dropped not in crossgl, dropped


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("backend", ["metal", "cuda", "hip", "directx", "opengl"])
def test_helpers_no_kernel_reaches_do_not_block_targets(tmp_path, source, backend):
    code = HELPERS
    if source == "hip":
        code = "#include <hip/hip_runtime.h>\n" + code
    output = _translate(tmp_path, source, code, backend)

    assert "aligned16" not in output
    _compile(tmp_path, output, backend)


@pytest.mark.parametrize("source", SOURCES)
def test_a_program_without_kernels_keeps_every_helper(tmp_path, source):
    code = """
        __device__ inline float twice(float x) { return 2.0f * x; }
        static __device__ float thrice(float x) { return 3.0f * x; }
    """
    if source == "hip":
        code = "#include <hip/hip_runtime.h>\n" + code
    crossgl = _import(tmp_path, source, code)

    assert "twice(" in crossgl
    assert "thrice(" in crossgl


@pytest.mark.parametrize("source", SOURCES)
def test_helpers_a_host_function_calls_stay(tmp_path, source):
    code = """
        __device__ inline float from_host(float x) { return x * 4.0f; }
        void launch_helper(float* v) { float y = from_host(1.0f); (void)y; (void)v; }
        extern "C" __global__ void k(float* v) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            v[i] = v[i] * 2.0f;
        }
    """
    if source == "hip":
        code = "#include <hip/hip_runtime.h>\n" + code
    crossgl = _import(tmp_path, source, code)

    assert "from_host(" in crossgl


def test_operator_functions_stay(tmp_path):
    crossgl = _import(
        tmp_path,
        "cuda",
        """
        struct V { float x; };
        __device__ inline V operator+(V a, V b) { V r; r.x = a.x + b.x; return r; }
        extern "C" __global__ void k(V* v) {
            unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
            v[i] = v[i] + v[i];
        }
        """,
    )

    assert "v[i] = V_add(v[i], v[i]);" in crossgl
