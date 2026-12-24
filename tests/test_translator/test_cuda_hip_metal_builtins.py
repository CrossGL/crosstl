"""CUDA and HIP output of the Metal built-ins CUDA and HIP do not declare.

A Metal kernel's sequentially consistent atomics import as relaxed atomics between two ``atomicThreadFence`` calls,
its weak compare-exchange as ``atomicCompareExchangeWeak``, and ``max3`` and ``min3`` as themselves (its two-operand
``sincos`` imports as a CrossGL helper of ``sin`` and ``cos``). CUDA and HIP output wrote each call as it stands and was refused, and atomics on 64-bit integers, which
both declare, and the bitwise compare-and-swap of a float were refused as well.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.cuda_metal_builtins import (
    generate_metal_builtin_call,
)

BACKENDS = ["cuda", "hip"]

METAL_ATOMICS = """
#include <metal_stdlib>
using namespace metal;
kernel void probe(device const int* iin [[buffer(0)]], device atomic_int* counts [[buffer(1)]],
                  device atomic_uint* flags [[buffer(2)]], device atomic_ulong* wide [[buffer(3)]],
                  device int* outp [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    uint i = id.x;
    int seen = atomic_fetch_add(&counts[i], iin[i]);
    int expected = iin[i];
    bool swapped = atomic_compare_exchange_weak_explicit(&counts[i], &expected, 7,
                                                         memory_order_relaxed, memory_order_relaxed);
    uint wanted = 3u;
    bool flagged = atomic_compare_exchange_weak(&flags[i], &wanted, 4u);
    atomic_max_explicit(&wide[i], ulong(iin[i]), memory_order_relaxed);
    atomic_min_explicit(&wide[i + 1u], ulong(seen), memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
    outp[i] = seen + expected + int(wanted) + (swapped ? 1 : 0) + (flagged ? 2 : 0);
}
"""

METAL_MATH = """
#include <metal_stdlib>
using namespace metal;
kernel void probe(device const float* fin [[buffer(0)]], device const int* iin [[buffer(1)]],
                  device float* outp [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    uint i = id.x;
    float3 a = float3(fin[i], fin[i + 1u], fin[i + 2u]);
    float3 c;
    float3 s = sincos(a, c);
    float cs;
    float ss = sincos(fin[i], cs);
    float3 hi = max3(a, s, c);
    int lo = min3(iin[i], iin[i + 1u], iin[i + 2u]);
    outp[i] = hi.x + s.y + c.z + ss + cs + float(lo) + min3(fin[i], 1.0f, -fin[i]);
}
"""

CROSSGL_ATOMICS = """
shader main {
    compute {
        layout(local_size_x = 64) in;
        RWStructuredBuffer<float> fvals;
        RWStructuredBuffer<int64> svals;
        RWStructuredBuffer<uint64> uvals;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float expected = 1.0;
            bool f = atomicCompareExchangeWeak(fvals[i], expected, 2.0);
            int64 s = int64(i);
            bool w = atomicCompareExchangeWeak(svals[i], s, int64(5));
            atomicMin(svals[i], s);
            atomicMax(svals[i], s);
            uint64 u = uint64(i);
            atomicAnd(uvals[i], u);
            atomicOr(uvals[i], u);
            atomicXor(uvals[i], u);
            atomicExchange(uvals[i], u);
            atomicCompSwap(uvals[i], u, u);
            float previous = atomicCompSwap(fvals[i], 1.0, expected);
            atomicThreadFence(mem_device | mem_texture, memory_order_acq_rel, thread_scope_system);
            atomicThreadFence(mem_device, memory_order_release, thread_scope_simdgroup);
            fvals[i] = expected + previous + (f ? 1.0 : 0.0) + (w ? 1.0 : 0.0);
        }
    }
}
"""

# int64_t and uint64_t are long and unsigned long on 64-bit Linux; CUDA and HIP declare the 64-bit atomics
# for long long* and unsigned long long* only.
FIXED_WIDTH_ATOMICS = """
shader main {
    compute {
        layout(local_size_x = 64) in;
        buffer int64_t* svals;
        buffer uint64_t* uvals;
        shared int64_t lowest;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            atomicMax(svals[i], int64_t(3));
            atomicMin(lowest, int64_t(2));
            atomicMin(uvals[i], uint64_t(3));
            atomicAdd(uvals[i], uint64_t(1));
        }
    }
}
"""


def _generate(tmp_path, backend, source, suffix=".cgl"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _flat(code):
    return " ".join(code.split())


@pytest.mark.parametrize("backend", BACKENDS)
def test_metal_atomics_fence_and_compare_exchange(tmp_path, backend):
    code = _flat(_generate(tmp_path, backend, METAL_ATOMICS, ".metal"))

    # The sequentially consistent fetch-add is a relaxed atomicAdd between two device fences.
    assert (
        "__threadfence(); int seen = atomicAdd(&counts[i], iin[i]); __threadfence();"
        in code
    )
    assert "atomicThreadFence" not in code
    assert (
        "__device__ inline bool cgl_atomic_compare_exchange_weak_int(int* object, int& expected, int desired)"
        in code
    )
    assert (
        "int observed = atomicCAS(object, expected, desired); bool matched = observed == expected; "
        "expected = observed; return matched;" in code
    )
    assert "cgl_atomic_compare_exchange_weak_int(&(counts[i]), expected, 7)" in code
    assert (
        "__threadfence(); bool flagged = cgl_atomic_compare_exchange_weak_uint(&(flags[i]), wanted, 4u); "
        "__threadfence();" in code
    )
    assert "atomicMax(&wide[i], static_cast<unsigned long long>(iin[i]));" in code
    assert "atomicMin(&wide[(i + 1u)], static_cast<unsigned long long>(seen));" in code
    # A threadgroup-scope fence is the block fence, and a relaxed fence orders nothing.
    assert "__threadfence_block();" in code
    assert "__threadfence_block(); (void)0;" in code


@pytest.mark.parametrize("backend", BACKENDS)
def test_crossgl_wide_and_float_atomics(tmp_path, backend):
    code = _flat(_generate(tmp_path, backend, CROSSGL_ATOMICS))

    assert (
        "int observed = atomicCAS(reinterpret_cast<int*>(object), __float_as_int(expected), "
        "__float_as_int(desired)); bool matched = observed == __float_as_int(expected); "
        "expected = __int_as_float(observed);" in code
    )
    assert (
        "unsigned long long observed = atomicCAS(reinterpret_cast<unsigned long long*>(object), "
        "static_cast<unsigned long long>(expected), static_cast<unsigned long long>(desired)); "
        "bool matched = observed == static_cast<unsigned long long>(expected); "
        "expected = static_cast<long long>(observed);" in code
    )
    for call in ("atomicMin(&svals[i], s)", "atomicMax(&svals[i], s)"):
        assert call in code
    for call in ("atomicAnd", "atomicOr", "atomicXor", "atomicExch"):
        assert f"{call}(&uvals[i], u)" in code
    assert "atomicCAS(&uvals[i], u, u)" in code
    # A float compare-and-swap compares bits, on the int overload.
    assert (
        "__device__ inline float cgl_atomicCAS_float(float* object, float compare, float value) "
        "{ return __int_as_float(atomicCAS(reinterpret_cast<int*>(object), __float_as_int(compare), "
        "__float_as_int(value))); }" in code
    )
    assert "float previous = cgl_atomicCAS_float(&fvals[i], 1.0f, expected);" in code
    assert "__threadfence_system();" in code
    assert "__threadfence_block();" in code


@pytest.mark.parametrize("backend", BACKENDS)
def test_fixed_width_atomic_targets_take_the_long_long_overloads(tmp_path, backend):
    code = _flat(_generate(tmp_path, backend, FIXED_WIDTH_ATOMICS))

    assert "atomicMax(reinterpret_cast<long long*>(&svals[i]), int64_t(3));" in code
    assert "atomicMin(reinterpret_cast<long long*>(&lowest), int64_t(2));" in code
    assert (
        "atomicMin(reinterpret_cast<unsigned long long*>(&uvals[i]), uint64_t(3));"
        in code
    )
    assert (
        "atomicAdd(reinterpret_cast<unsigned long long*>(&uvals[i]), uint64_t(1));"
        in code
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_metal_max3_min3_and_sincos(tmp_path, backend):
    code = _flat(_generate(tmp_path, backend, METAL_MATH, ".metal"))

    assert "max3" not in code and "min3" not in code
    assert "cgl_float3_max(a, cgl_float3_max(s, c))" in code
    # The Metal importer writes the two-operand sincos as a CrossGL helper of sin and cos.
    assert "sincos" not in code.replace("__crossgl_metal_sincos_default", "")


REFUSED = [
    (
        "atomicCompareExchangeWeak(vals[i], 1, 2);",
        "the expected value is not an assignable value",
    ),
    (
        "float e = 1.0; atomicCompareExchangeWeak(vals[i], e, 2);",
        "the expected value does not have the atomic object's type",
    ),
    (
        "atomicThreadFence(mem_device, memory_order_seq_cst, 3);",
        "the thread scope is not a thread_scope_* constant",
    ),
    (
        "atomicThreadFence(7, memory_order_seq_cst, thread_scope_device);",
        "the memory flags are not mem_* constants",
    ),
    # CrossGL's sincos takes one value and two outputs; the two-operand form is Metal's alone.
    (
        "int c; int s = sincos(vals[i], c);",
        "sincos: it takes 1 value and 2 output operands",
    ),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("statement", "reason"), REFUSED)
def test_calls_without_a_faithful_lowering_are_refused(
    tmp_path, backend, statement, reason
):
    source = (
        "shader main { compute { layout(local_size_x = 64) in; RWStructuredBuffer<int> vals; "
        f"void main() {{ uint i = gl_GlobalInvocationID.x; {statement} }} }} }}"
    )
    with pytest.raises(Exception) as error:
        _generate(tmp_path, backend, source)
    assert reason in str(error.value)


def test_other_calls_are_left_to_the_generator():
    assert generate_metal_builtin_call(None, "max", [], Exception, None) is None
    # CrossGL's sincos keeps the lowering of c_pointer_math.
    assert (
        generate_metal_builtin_call(None, "sincos", [1, 2, 3], Exception, None) is None
    )


def _compile(tmp_path, tool, args, code, suffix):
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    source = tmp_path / f"metal_builtins{suffix}"
    source.write_text(code)
    result = subprocess.run(
        [tool, *args, str(source), "-o", str(tmp_path / "metal_builtins.o")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


SOURCES = [
    (METAL_ATOMICS, ".metal"),
    (METAL_MATH, ".metal"),
    (CROSSGL_ATOMICS, ".cgl"),
    (FIXED_WIDTH_ATOMICS, ".cgl"),
]
IDS = ["metal-atomics", "metal-math", "crossgl-atomics", "fixed-width-atomics"]


@pytest.mark.parametrize(("source", "suffix"), SOURCES, ids=IDS)
def test_nvcc_compiles(tmp_path, source, suffix):
    code = _generate(tmp_path, "cuda", source, suffix)
    _compile(tmp_path, "nvcc", ["-std=c++17", "-c"], code, ".cu")


@pytest.mark.parametrize(("source", "suffix"), SOURCES, ids=IDS)
def test_hipcc_compiles(tmp_path, source, suffix):
    code = _generate(tmp_path, "hip", source, suffix)
    _compile(
        tmp_path,
        "hipcc",
        ["-std=c++17", "-c", "--offload-arch=gfx90a"],
        code,
        ".hip",
    )
