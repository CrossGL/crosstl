"""Functions that give pointers back through their parameters."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

HALVES = """
__device__ void halves(const int* v, const int** low, const int** high, int n) {
    *low = v;
    *high = v + n;
}
extern "C" __global__ void run(const int* a, int* o) {
    const int* low;
    const int* high;
    halves(a, &low, &high, 4);
    o[threadIdx.x] = low[threadIdx.x] * 100 + high[threadIdx.x];
}
"""
HALVES_BY_REFERENCE = (
    HALVES.replace("** low", "*& low")
    .replace("** high", "*& high")
    .replace("*low", "low")
    .replace("*high", "high")
    .replace("const int low", "const int* low")
    .replace("const int high", "const int* high")
    .replace("&low, &high", "low, high")
)
SHARED = """
__device__ void halves(int* v, int** low, int** high) { *high = v + 4; *low = v; }
__device__ void start(int* v, int** low, int** high) { halves(v, low, high); (*low)++; }
extern "C" __global__ void run(const int* a, int* o) {
    __shared__ int s[8];
    s[threadIdx.x] = a[threadIdx.x];
    __syncthreads();
    int* low;
    int* high;
    start(s, &low, &high);
    if (threadIdx.x < 4) o[threadIdx.x] = low[threadIdx.x] * 100 + high[threadIdx.x];
}
"""
STEPS = """
__device__ int next(const int** p) { int v = **p; ++*p; return v; }
__device__ int take(const int** p) { return next(p) * 10 + next(p); }
extern "C" __global__ void run(const int* a, int* o) {
    const int* p = a + threadIdx.x;
    int x = take(&p);
    o[threadIdx.x] = x * 10 + next(&p);
}
"""
TURNS = """
__device__ void turn(int** from, int** to) { int* kept = *from; *from = *to; *to = kept; }
extern "C" __global__ void run(int* a, int* o) {
    int* from = a;
    int* to = o;
    for (int k = 0; k < 5; ++k) {
        to[threadIdx.x] = from[threadIdx.x] * 2 + k;
        turn(&from, &to);
    }
}
"""
# The first argument is the variable that the first reference assigns.
SAME_VARIABLE = """
__device__ void both(int* v, int** low, int** high) { *low = v + 2; *high = v + 1; }
extern "C" __global__ void run(int* a, int* o) {
    int* p = a;
    int* q;
    both(p, &p, &q);
    o[threadIdx.x] = p[threadIdx.x] * 100 + q[threadIdx.x];
}
"""
CHOICE = """
__device__ bool pick(int* a, int* b, bool second, int** out) {
    if (second) {
        *out = b;
        return true;
    }
    *out = a;
    return false;
}
extern "C" __global__ void run(int* a, int* o) {
    int* p;
    bool second = pick(a, a + 3, threadIdx.x % 2 == 1, &p);
    o[threadIdx.x] = p[threadIdx.x] * 10 + (second ? 1 : 0);
}
"""
# The search returns from within its loop, and beside another operand of the condition.
SEARCH = """
__device__ bool find(const int* v, int n, int wanted, const int** at) {
    for (int k = 0; k < n; ++k) {
        for (int twice = 0; twice < 2; ++twice) {
            if (v[k] * 2 + twice == wanted) {
                *at = v + k;
                return true;
            }
        }
    }
    return false;
}
extern "C" __global__ void run(const int* a, int* o) {
    const int* at = a;
    int n = threadIdx.x;
    if (find(a, 7, 2 * n + 7, &at) && n < 3) o[n] = at[1]; else o[n] = -at[0];
}
"""
LIST = """
__device__ void fill(const int* v, const int** list, int n) {
    for (int k = 0; k < n; ++k) list[k] = v + 2 * k;
}
extern "C" __global__ void run(const int* a, int* o) {
    const int* list[3];
    fill(a, list, 3);
    o[threadIdx.x] = list[0][threadIdx.x] * 100 + list[2][threadIdx.x];
}
"""
TYPES = """
template <typename T> __device__ void split(T* v, T** low, T** high, int n) { *low = v; *high = v + n; }
struct Span { const int* start; int size; };
__device__ void open(const int* v, Span* s) { s->start = v + 1; s->size = 3; }
extern "C" __global__ void run(const int* a, int* o) {
    Span s;
    const int* low;
    const int* high;
    float t[2] = {0.5f, 2.0f};
    float* first;
    float* second;
    split(a, &low, &high, 2);
    split(t, &first, &second, 1);
    open(low, &s);
    split(s.start, &s.start, &low, 1);
    o[threadIdx.x] = s.start[threadIdx.x] * 100 + low[threadIdx.x] * 10 + s.size + int(second[0]) + high[0];
}
"""
A = [3, 1, 4, 1, 5, 9, 2, 6]


def _found(n):
    for k in range(7):
        if 2 * n + 7 in (A[k] * 2, A[k] * 2 + 1):
            return A[k + 1] if n < 3 else -A[k]
    return -A[0]


def _turned():
    a, o = list(A), [0] * 8
    for k in range(5):
        o = [value * 2 + k for value in a]
        a, o = o, a
    return a[:4]


PROGRAMS = {
    "halves": (HALVES, [A[i] * 100 + A[i + 4] for i in range(4)]),
    "references": (HALVES_BY_REFERENCE, [A[i] * 100 + A[i + 4] for i in range(4)]),
    "shared": (SHARED, [A[i + 1] * 100 + A[i + 4] for i in range(4)]),
    "steps": (STEPS, [A[i] * 100 + A[i + 1] * 10 + A[i + 2] for i in range(4)]),
    "turns": (TURNS, _turned()),
    "same": (SAME_VARIABLE, [A[i + 2] * 100 + A[i + 1] for i in range(4)]),
    "search": (SEARCH, [_found(i) for i in range(4)]),
    "list": (LIST, [A[i] * 100 + A[i + 4] for i in range(4)]),
    "types": (
        TYPES,
        [A[i + 1] * 100 + A[i + 2] * 10 + 3 + 2 + A[2] for i in range(4)],
    ),
    "choice": (CHOICE, [A[i + 3 * (i % 2)] * 10 + i % 2 for i in range(4)]),
}


@pytest.mark.parametrize("name", PROGRAMS)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target, name):
    source, expected = PROGRAMS[name]
    size = 8 if name == "shared" else 4
    found = kernel_values(
        tmp_path,
        source,
        target,
        [("i", A), ("i", [0] * 8)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [size, 1, 1]},
    )
    assert list(found[1])[:4] == expected


METAL = """
#include <metal_stdlib>
using namespace metal;
void halves(const device int* v, const device int* thread* low, const device int* thread& high) {
    *low = v;
    high = v + 4;
}
void turn(device int* thread* from, device int* thread* to) { device int* kept = *from; *from = *to; *to = kept; }
int next(const device int* thread* p) { int v = **p; ++*p; return v; }
kernel void run(device int* a [[buffer(0)]], device int* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const device int* low;
    const device int* high;
    halves(a, &low, high);
    const device int* thread* moved = &low;
    *moved = a + i;
    int value = next(moved) * 100 + next(&low) * 10 + high[i];
    device int* from = a;
    device int* to = o;
    turn(&from, &to);
    from[i] = value;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values_of_metal_pointers(tmp_path, target):
    found = kernel_values(tmp_path, METAL, target, [("i", A), ("i", [0] * 8)], 4)
    assert list(found[1])[:4] == [
        A[i] * 100 + A[i + 1] * 10 + A[i + 4] for i in range(4)
    ]


def test_metal_output_keeps_its_references(tmp_path):
    path = tmp_path / "run.metal"
    path.write_text(METAL)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "const device int* thread& low, const device int* thread& high" in code
    assert "halves(a, low, high);" in code
    assert "turn(from, to);" in code


@pytest.mark.parametrize("name", PROGRAMS)
def test_metal_output_names_the_memory_of_every_pointer(tmp_path, name):
    path = tmp_path / "run.cu"
    path.write_text(PROGRAMS[name][0])
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    if validators.available("metal"):
        result = validators.validate("metal", code, "compute")
        assert result.accepted, result.log
    assert "**" not in code


HALVES = {
    ".hip": (
        """
#include <hip/hip_runtime.h>
__device__ void halves(const int* v, const int** low, const int*& high) { *low = v; high = v + 4; }
extern "C" __global__ void run(const int* a, int* o) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int *low, *high;
    halves(a, &low, high);
    o[i] = low[i] * 100 + high[i];
}
"""
    ),
    ".cl": (
        """
void halves(__global const int* v, __global const int** low, __global const int** high) { *low = v; *high = v + 4; }
__kernel void run(__global const int* a, __global int* o) {
    int i = get_global_id(0);
    __global const int *low, *high;
    halves(a, &low, &high);
    o[i] = low[i] * 100 + high[i];
}
"""
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", HALVES)
def test_values_of_hip_and_opencl_pointers(tmp_path, suffix, target):
    options = (
        {"source_options": {"threadgroup_size": [1, 1, 1]}} if suffix == ".hip" else {}
    )
    buffers = [("i", A), ("i", [0] * 8)]
    found = kernel_values(
        tmp_path, HALVES[suffix], target, buffers, 4, suffix=suffix, **options
    )
    assert list(found[1])[:4] == [A[i] * 100 + A[i + 4] for i in range(4)]


@pytest.mark.parametrize("suffix", HALVES)
def test_opencl_output_reads_a_constant_buffer_through_a_later_assignment(
    tmp_path, suffix
):
    path = tmp_path / f"run{suffix}"
    path.write_text(HALVES[suffix])
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "__global const int* low;" in code
    if validators.available("opencl"):
        result = validators.validate("opencl", code, "compute")
        assert result.accepted, result.log


# Keep a pointer to a reference across the return of a call, then write
# through it or read it after the caller changes the object it names.
REBOUND = """
struct Slot { int item; };
void redirect(thread int* thread& p, thread int& dest) { p = &dest; }
void remember(const thread int* thread* p, const thread int& dest) { *p = &dest; }
void forwardTo(const thread int* thread* p, const thread int& dest) { remember(p, dest); }

kernel void run(device int* o [[buffer(0)]]) {
    int first = 5;
    int next = 10;
    thread int* p = &first;
    redirect(p, next);
    *p += 2;

    Slot s;
    s.item = 8;
    thread int* m = &first;
    redirect(m, s.item);
    *m += 6;

    int a[2] = {4, 8};
    int i = 1;
    const thread int* q = &first;
    forwardTo(&q, a[i]);
    --i;
    a[1] += 7;

    o[0] = first;
    o[1] = next;
    o[2] = s.item;
    o[3] = *q;
    o[4] = a[i];
}
"""
REBOUND_CUDA = (
    REBOUND.replace("* thread", "*")
    .replace("thread ", "")
    .replace("\nvoid ", "\n__device__ void ")
    .replace(
        "kernel void run(device int* o [[buffer(0)]])",
        'extern "C" __global__ void run(int* o)',
    )
)


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", [".metal", ".cu", ".hip"])
def test_pointer_output_can_retain_the_address_of_a_reference(tmp_path, target, suffix):
    source = REBOUND if suffix == ".metal" else REBOUND_CUDA
    found = kernel_values(tmp_path, source, target, [("i", [0] * 5)], 1, suffix=suffix)
    assert list(found[0]) == [5, 12, 14, 15, 4]
