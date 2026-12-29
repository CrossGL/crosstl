"""Values of Metal kernels in the forms that SPIRV-Cross writes, run in every target."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

# SPIRV-Cross holds each array of a shader in this structure, which C++ can copy.
ARRAY = """
template<typename T, size_t Num>
struct spvUnsafeArray
{
    T elements[Num ? Num : 1];

    thread T& operator [] (size_t pos) thread { return elements[pos]; }
    constexpr const thread T& operator [] (size_t pos) const thread { return elements[pos]; }
    device T& operator [] (size_t pos) device { return elements[pos]; }
    constexpr const device T& operator [] (size_t pos) const device { return elements[pos]; }
    constexpr const constant T& operator [] (size_t pos) const constant { return elements[pos]; }
    threadgroup T& operator [] (size_t pos) threadgroup { return elements[pos]; }
    constexpr const threadgroup T& operator [] (size_t pos) const threadgroup { return elements[pos]; }
};
template<typename T, uint A>
inline void spvArrayCopyFromStackToStack1(thread T (&dst)[A], thread const T (&src)[A])
{
    for (uint i = 0; i < A; i++)
    {
        dst[i] = src[i];
    }
}
"""

WRAPPED = HEADER + ARRAY + """
struct Item { float2 at; float weight; };
constant spvUnsafeArray<float, 3> weights = spvUnsafeArray<float, 3>({ 0.5, 2.0, 4.0 });
static inline __attribute__((always_inline))
float pick(spvUnsafeArray<Item, 2> items, int i)
{
    Item copied[2];
    spvArrayCopyFromStackToStack1(copied, items.elements);
    return copied[i].at.y * copied[i].weight;
}
struct Values { float fin[1]; };
kernel void main0(device Values& a [[buffer(0)]], device Values& o [[buffer(1)]],
                  uint3 id [[thread_position_in_grid]])
{
    spvUnsafeArray<Item, 2> items;
    items[0].at = float2(a.fin[0], a.fin[1]);
    items[0].weight = weights[id.x];
    items[1].at = float2(a.fin[2], a.fin[3]);
    items[1].weight = weights[id.x + 1u];
    o.fin[id.x * 2u] = pick(items, 0);
    o.fin[id.x * 2u + 1u] = pick(items, 1);
}
"""

OPEN_ENDED = HEADER + """
struct Counted { uint count; float3 dir; float scale; float fin[1]; };
struct Out { float m[1]; };
struct Pairs { uint n; packed_float3 p; float2 at[1][2]; };
static inline float tail_at(thread const uint& i, device const Counted& a) { return a.fin[i] * a.scale; }
static inline void put(device Out& o, uint i, float v) { o.m[i] = v; o.m[0] += 1.0; }
kernel void main0(device Counted& a [[buffer(0)]], device Out& b [[buffer(1)]], device Pairs& c [[buffer(2)]],
                  uint3 g [[thread_position_in_grid]])
{
    uint k = 2u;
    put(b, 1u, tail_at(k, a));
    b.m[2] = a.fin[1] + a.dir.y;
    c.at[k][1].y = 4.0;
    c.at[0][0] = float2(b.m[1], c.p.z);
    device float* t = &a.fin[0];
    b.m[3] = t[k + 1u];
}
"""

COLUMNS = HEADER + """
kernel void main0(device float2x2* a [[buffer(0)]], device float* o [[buffer(1)]], device float3x4* c [[buffer(2)]],
                  uint i [[thread_position_in_grid]])
{
    ((device float*)&a[0][1])[0] += 32.0;
    ((device float*)&c[0][1])[i + 3] = 5.0;
    float2x2 l = a[1];
    ((thread float*)&l[1])[1] += 1.0;
    ((thread float*)&l[0])[i] += 16.0;
    o[0] = l[0][0] + 100.0 * l[1][1];
    o[1] = c[0][1].w + c[0][2].x;
}
"""

NESTED = HEADER + """
constant float table[2][3] = {{1, 2, 3}, {4, 5, 6}};
float at(constant float (&src)[2][3], int i, int j) { return src[i][j]; }
float row(constant float (&src)[3], int i) { return src[i]; }
float deep(constant float (&src)[2][2][3], int i) { return at(src[i], 1, 2) + row(src[i][1], 0) * 0.5f; }
float total(constant array<array<float, 3>, 2>& src)
{
    float s = 0;
    for (uint k = 0; k < src[0].size(); ++k) s += src[1][k];
    return s * src.size();
}
void put(device float (&dst)[2][3], int i, float v) { dst[i][1] = v; dst[i][2] += v; }
kernel void main0(constant float (&b)[2][2][3] [[buffer(0)]], device float (&o)[2][3] [[buffer(1)]],
                  constant array<array<float, 3>, 2>& c [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    constant float (&r)[3] = b[1][0];
    o[0][0] = deep(b, 1) + at(table, 1, 0) * 100;
    put(o, 0, row(r, 2));
    o[1][0] = total(c) + row(table[0], 1) * 1000;
    put(o, 1, r[1]);
}
"""

SIGNED = HEADER + """
kernel void main0(device uint* u [[buffer(0)]], device int* s [[buffer(1)]], device uint* o [[buffer(2)]],
                  uint i [[thread_position_in_grid]])
{
    atomic_fetch_max_explicit((device atomic_int*)&u[0], int(i) - 4, memory_order_relaxed);
    atomic_fetch_min_explicit((device atomic_int*)&u[1], int(i) - 4, memory_order_relaxed);
    atomic_fetch_max_explicit((device atomic_uint*)&s[0], i == 3 ? 0xFFFFFFFEu : i, memory_order_relaxed);
    atomic_fetch_min_explicit((device atomic_uint*)&s[1], i + 7u, memory_order_relaxed);
    atomic_fetch_add_explicit((device atomic_int*)&u[2], -int(i), memory_order_relaxed);
    o[i] = uint(s[2 + i % 2]);
}
"""

# source, buffers, workgroups, and the values that some of the buffers hold afterwards
KERNELS = {
    "arrays in a structure": (
        WRAPPED,
        [("f", [1.0, 2.0, 3.0, 5.0]), ("f", [0.0] * 4)],
        2,
        {1: [1.0, 10.0, 4.0, 20.0]},
    ),
    "a last member of open length": (
        OPEN_ENDED,
        [
            # count, padding, dir and its fourth lane, scale, fin
            ("f", [0.0] * 5 + [7.0] + [0.0] * 2 + [2.0, 1.0, 3.0, 5.0, 8.0]),
            ("f", [0.0] * 4),
            ("f", [0.0, 1.0, 2.0, 3.0] + [0.0] * 12),
        ],
        1,
        {
            1: [1.0, 10.0, 10.0, 8.0],
            2: [0.0, 1.0, 2.0, 3.0, 10.0, 3.0] + [0.0] * 9 + [4.0],
        },
    ),
    "one element of a matrix column": (
        COLUMNS,
        [
            ("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            ("f", [0.0] * 2),
            ("f", [float(k) for k in range(12)]),
        ],
        1,
        {
            0: [1.0, 2.0, 35.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            1: [921.0, 13.0],
            2: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 8.0, 9.0, 10.0, 11.0],
        },
    ),
    "arrays of arrays passed to functions": (
        NESTED,
        [
            ("f", [float(k) for k in range(1, 13)]),
            ("f", [1.0] * 6),
            ("f", [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        ],
        1,
        {1: [417.0, 9.0, 10.0, 2300.0, 8.0, 9.0]},
    ),
    "atomics of the other sign": (
        SIGNED,
        [
            ("I", [0xFFFFFFF0, 0xFFFFFFFF, 100, 0]),
            ("i", [5, -1, 33, -34]),
            ("I", [0] * 8),
        ],
        8,
        {
            0: [3, 0xFFFFFFFC, 72, 0],
            1: [-2, 7, 33, -34],
            2: [33, 0xFFFFFFDE] * 4,
        },
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", KERNELS)
def test_a_kernel_leaves_the_values_that_metal_leaves(tmp_path, name, target):
    source, buffers, groups, wanted = KERNELS[name]

    found = kernel_values(tmp_path, source, target, buffers, groups)

    for index, values in wanted.items():
        assert list(found[index]) == pytest.approx(values), index
