"""HLSL output keeps the element offset of pointer atomic destinations.

A helper's storage or workgroup pointer parameter lowers to its backing buffer
or ``groupshared`` array plus an element offset. An indexed atomic destination
such as ``&c[1]`` imports as ``c[1]`` and indexed the resource with
``c_offset + 1``, whereas a bare pointer destination ``c`` (or pointer
arithmetic ``c + 1``) stayed a pointer expression, skipped typed-buffer atomic
lowering, and printed ``InterlockedAdd(c, v)`` on the whole buffer (#5303).
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import DirectXRefusal

CUDA_BARE_HELPER = """
__device__ void bump(int* c, int v) { atomicAdd(c, v); }
__global__ void k(const int* x, int* counter) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    bump(counter, x[i]);
}
"""

CUDA_INDEXED_HELPER = """
__device__ void bump(int* c, int v) { atomicAdd(&c[1], v); }
__global__ void k(const int* x, int* counter) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    bump(counter, x[i]);
}
"""

HIP_BARE_HELPER = """
__device__ void bump(int* c, int v) { atomicAdd(c, v); }
__global__ void k(const int* x, int* counter) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    bump(counter + (i & 1u), x[i]);
}
"""

OPENCL_BARE_HELPER = """
void bump(__global int* c, int v) { atomic_add(c, v); }
__kernel void k(__global const int* x, __global int* counter) {
    uint i = get_global_id(0);
    bump(counter + (i & 1u), x[i]);
}
"""

CUDA_ALL_INTEGER_ATOMICS = """
__device__ int apply_all(int* c, int v) {
    atomicMin(c, v);
    atomicMax(c + 1, v);
    atomicAnd(c, v);
    atomicOr(c, v);
    atomicXor(c, v);
    atomicExch(c, v);
    int prev = atomicCAS(c, 0, v);
    int* alias = c + 2;
    c += 3;
    atomicAdd(alias, v);
    return prev + atomicAdd(c, v);
}
__global__ void k(int* counter) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    counter[0] = apply_all(counter + (i & 1u), 5);
}
"""

OPENCL_ALL_INTEGER_ATOMICS = """
int apply_all(__global int* c, int v) {
    atomic_sub(c, v);
    atomic_min(c, v);
    atomic_max(c, v);
    atomic_and(c, v);
    atomic_or(c, v);
    atomic_xor(c, v);
    atomic_xchg(c, v);
    atomic_cmpxchg(c, 0, v);
    atomic_inc(c);
    atomic_dec(c);
    return atomic_add(c + 1, v);
}
__kernel void k(__global int* counter) {
    uint i = get_global_id(0);
    counter[i] = apply_all(counter + (i & 1u), 3);
}
"""

CUDA_FLOAT_AND_STRUCT_MEMBER = """
struct Bucket {
    int tag;
    int total;
};
__device__ float bump_float(float* c, float v) {
    return atomicAdd(c, v);
}
__device__ void bump_member(Bucket* b, int v) {
    atomicAdd(&b->total, v);
}
__global__ void k(float* weights, Bucket* buckets) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    weights[0] = bump_float(weights + (i & 1u), 1.5f);
    bump_member(buckets + (i & 1u), 7);
}
"""

CUDA_SHARED_AND_GLOBAL_HELPER = """
__device__ void bump(int* c, int v) { atomicAdd(c, v); }
__global__ void k(int* counter) {
    __shared__ int scratch[4];
    if (threadIdx.x < 4u) {
        scratch[threadIdx.x] = 0;
    }
    __syncthreads();
    bump(scratch + 1, 2);
    __syncthreads();
    bump(counter + 3, scratch[1]);
}
"""

OPENCL_LOCAL_POINTER_HELPER = """
void bump(__local int* s, int v) { atomic_add(s, v); }
__kernel void k(__local int* scratch, __global int* out) {
    uint lid = get_local_id(0);
    bump(scratch + 1, 1);
    barrier(CLK_LOCAL_MEM_FENCE);
    out[lid] = scratch[lid];
}
"""

CROSSGL_LOAD_STORE_AND_WEAK_CAS = """
shader PointerAtomics {
    int step_once(device int* c, int expected, int desired) {
        atomicStore(c, expected);
        bool ok = atomicCompareExchangeWeak(c + 1, expected, desired);
        int cur = atomicLoad(c);
        return ok ? cur : expected;
    }
    compute {
        RWStructuredBuffer<int> buf @register(u0);
        @numthreads(1, 1, 1)
        void main(uvec3 id @gl_GlobalInvocationID) {
            int e = 0;
            buf[0] = step_once(buf + int(id.x), e, 5);
        }
    }
}
"""

CROSSGL_READONLY_POINTER = """
shader ReadonlyPointerAtomic {
    void bad(const device int* c) {
        atomicAdd(c, 1);
    }
    compute {
        StructuredBuffer<int> src @register(t0);
        @numthreads(1, 1, 1)
        void main() {
            bad(src);
        }
    }
}
"""


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def _dxc(tmp_path, code, *, defines=()):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("DXC is not installed")
    path = tmp_path / "kernel.hlsl"
    path.write_text(code, encoding="utf-8")
    command = [
        dxc,
        "-T",
        "cs_6_6",
        "-E",
        "CSMain",
        "-WX",
        *(f"-D{define}" for define in defines),
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_cuda_bare_pointer_helper_indexes_with_offset(tmp_path):
    code = _translate(tmp_path, CUDA_BARE_HELPER, ".cu")
    assert "void bump(RWStructuredBuffer<int> c, int64_t c_offset, int v)" in code
    assert "InterlockedAdd(c[uint(c_offset)], v);" in code
    assert "InterlockedAdd(c, v)" not in code
    assert "bump(counter, int64_t(0), x[i]);" in code


def test_cuda_indexed_pointer_helper_keeps_combined_offset(tmp_path):
    code = _translate(tmp_path, CUDA_INDEXED_HELPER, ".cu")
    assert "InterlockedAdd(c[uint((c_offset + 1))], v);" in code
    assert "InterlockedAdd(c, v)" not in code


@pytest.mark.parametrize(
    ("source", "suffix"),
    [
        (HIP_BARE_HELPER, ".hip"),
        (OPENCL_BARE_HELPER, ".cl"),
    ],
    ids=["hip", "opencl"],
)
def test_hip_and_opencl_bare_pointer_helpers_forward_caller_offset(
    tmp_path, source, suffix
):
    code = _translate(tmp_path, source, suffix)
    assert "void bump(RWStructuredBuffer<int> c, int64_t c_offset, int v)" in code
    assert "InterlockedAdd(c[uint(c_offset)], v);" in code
    assert "InterlockedAdd(c, v)" not in code
    assert "bump(counter, int64_t((i & 1u)), x[i]);" in code


def test_cuda_all_integer_atomics_on_pointer_parameters_and_aliases(tmp_path):
    code = _translate(tmp_path, CUDA_ALL_INTEGER_ATOMICS, ".cu")
    assert "InterlockedMin(c[uint(c_offset)], v);" in code
    assert "InterlockedMax(c[uint((c_offset + 1))], v);" in code
    assert "InterlockedAnd(c[uint(c_offset)], v);" in code
    assert "InterlockedOr(c[uint(c_offset)], v);" in code
    assert "InterlockedXor(c[uint(c_offset)], v);" in code
    assert "InterlockedExchange(c[uint(c_offset)], v, " in code
    assert "InterlockedCompareExchange(c[uint(c_offset)], 0, v, prev);" in code
    assert "int64_t alias_offset = int64_t((c_offset + 2));" in code
    assert "c_offset += int(3);" in code
    assert "InterlockedAdd(c[uint(alias_offset)], v);" in code
    assert "InterlockedAdd(c[uint(c_offset)], v, " in code


def test_opencl_all_integer_atomics_on_pointer_parameters(tmp_path):
    code = _translate(tmp_path, OPENCL_ALL_INTEGER_ATOMICS, ".cl")
    assert "InterlockedAdd(c[uint(c_offset)], -v);" in code
    assert "InterlockedMin(c[uint(c_offset)], v);" in code
    assert "InterlockedMax(c[uint(c_offset)], v);" in code
    assert "InterlockedAnd(c[uint(c_offset)], v);" in code
    assert "InterlockedOr(c[uint(c_offset)], v);" in code
    assert "InterlockedXor(c[uint(c_offset)], v);" in code
    assert "InterlockedExchange(c[uint(c_offset)], v, " in code
    assert "InterlockedCompareExchange(c[uint(c_offset)], 0, v, " in code
    assert "InterlockedAdd(c[uint(c_offset)], 1);" in code
    assert "InterlockedAdd(c[uint(c_offset)], -1);" in code
    assert "InterlockedAdd(c[uint((c_offset + 1))], v, " in code


def test_float_pointer_and_struct_member_pointer_atomics_keep_offsets(tmp_path):
    code = _translate(tmp_path, CUDA_FLOAT_AND_STRUCT_MEMBER, ".cu")
    assert "InterlockedAdd(" not in code.split("void bump_member")[0]
    assert "__crossgl_float_atomic_" in code
    assert "(c, uint(c_offset), v, " in code
    assert "InterlockedAdd(b[uint(b_offset)].total, v);" in code


def test_workgroup_pointer_helpers_keep_offset_for_bare_atomics(tmp_path):
    cuda_code = _translate(tmp_path, CUDA_SHARED_AND_GLOBAL_HELPER, ".cu")
    assert "InterlockedAdd(k_scratch[uint(c_offset)], v);" in cuda_code
    assert "InterlockedAdd(c[uint(c_offset)], v);" in cuda_code

    opencl_code = _translate(tmp_path, OPENCL_LOCAL_POINTER_HELPER, ".cl")
    assert "InterlockedAdd(scratch[uint(s_offset)], v);" in opencl_code


def test_crossgl_load_store_and_weak_compare_exchange_on_bare_pointers(tmp_path):
    code = _translate(tmp_path, CROSSGL_LOAD_STORE_AND_WEAK_CAS, ".cgl")
    assert "InterlockedExchange(c[uint(c_offset)], expected, " in code
    assert "(c, uint((c_offset + 1)), expected, desired)" in code
    assert "InterlockedOr(c[uint(c_offset)], 0, cur);" in code


def test_readonly_bare_pointer_atomic_is_refused(tmp_path):
    with pytest.raises(
        DirectXRefusal,
        match="DirectX typed buffer atomic 'atomicAdd' cannot write readonly StructuredBuffer<int>",
    ):
        _translate(tmp_path, CROSSGL_READONLY_POINTER, ".cgl")


@pytest.mark.parametrize(
    ("source", "suffix", "defines"),
    [
        (CUDA_BARE_HELPER, ".cu", ()),
        (CUDA_INDEXED_HELPER, ".cu", ()),
        (HIP_BARE_HELPER, ".hip", ()),
        (OPENCL_BARE_HELPER, ".cl", ()),
        (CUDA_ALL_INTEGER_ATOMICS, ".cu", ()),
        (OPENCL_ALL_INTEGER_ATOMICS, ".cl", ()),
        (CUDA_FLOAT_AND_STRUCT_MEMBER, ".cu", ()),
        (
            CUDA_SHARED_AND_GLOBAL_HELPER,
            ".cu",
            (
                "CROSSGL_WORKGROUP_SIZE_X=4",
                "CROSSGL_WORKGROUP_SIZE_Y=1",
                "CROSSGL_WORKGROUP_SIZE_Z=1",
            ),
        ),
        (
            OPENCL_LOCAL_POINTER_HELPER,
            ".cl",
            (
                "CROSSGL_WORKGROUP_SIZE_X=4",
                "CROSSGL_WORKGROUP_SIZE_Y=1",
                "CROSSGL_WORKGROUP_SIZE_Z=1",
            ),
        ),
        (CROSSGL_LOAD_STORE_AND_WEAK_CAS, ".cgl", ()),
    ],
)
def test_pointer_atomic_helpers_compile_with_dxc(tmp_path, source, suffix, defines):
    _dxc(tmp_path, _translate(tmp_path, source, suffix), defines=defines)
