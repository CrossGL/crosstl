"""Accesses to local variables through pointers of another type, at an index that is not a constant."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_KERNEL = """
#include <metal_stdlib>
using namespace metal;
struct Mixed { float3 a; half2 h; uchar4 b; float t[2]; };
float pick(thread packed_float3 (&a)[2], int n) { return ((thread float*)a)[n]; }
float pick_wide(thread float3 (&a)[2], int n) { return ((thread float*)a)[n]; }
void put(thread packed_float3 (&a)[2], int n) { ((thread float*)a)[n] = 50.0f; }
float sum(thread const float* p, int from, int to) { float s = 0; for (int i = from; i < to; i++) s += p[i]; return s; }
float3 second(thread const packed_float3* p, int n) { return p[n]; }
kernel void f(device const float* x [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    packed_float3 a[2];
    float3 b[2];
    for (int k = 0; k < 3; k++) { a[0][k] = x[k]; a[1][k] = x[3 + k]; b[0][k] = x[k]; b[1][k] = x[3 + k]; }
    float m = 0;
    o[16 * i] = ((thread float*)a)[i % 6];
    o[16 * i + 1] = ((thread float*)&a[1])[i % 3];
    o[16 * i + 2] = ((thread float*)b)[4 + i % 3];
    o[16 * i + 3] = pick(a, int(i % 6));
    o[16 * i + 4] = pick_wide(b, int(i % 3));
    ((thread float*)a)[(i + 1) % 6] = 90.0f;
    o[16 * i + 5] = a[0].x + a[0].y * 2 + a[0].z * 3 + a[1].x * 4 + a[1].y * 5 + a[1].z * 6;
    o[16 * i + 6] = sum((thread float*)a, 0, 6);
    put(a, int(i % 6));
    o[16 * i + 7] = second(a, int(i % 2)).y + second(a, 1).z;
    Mixed s;
    s.a = float3(x[0], x[1], x[2]); s.h = half2(x[3], x[4]); s.b = uchar4(1, 2, 3, 4); s.t[0] = x[5]; s.t[1] = x[0];
    o[16 * i + 8] = ((thread float*)&s)[i % 3];
    o[16 * i + 9] = float(((thread uchar*)&s)[20 + i % 4]);
    o[16 * i + 10] = ((thread half*)&s)[8 + i % 2];
    ((thread uint*)&s)[6 + i % 2] = as_type<uint>(7.5f);
    o[16 * i + 11] = s.t[0] * 100 + s.t[1];
    float3 v = float3(x[0], x[1], x[2]);
    ((thread float*)&v)[i % 3] = 70.0f;
    o[16 * i + 12] = v.x + v.y * 2 + v.z * 3;
    ((thread uchar*)&s)[20 + i % 4] = uchar(200 + i);
    o[16 * i + 13] = float(s.b.x) + s.b.y * 2 + s.b.z * 3 + s.b.w * 4;
    thread float* q = (thread float*)&s;
    o[16 * i + 14] = q[(i + 1) % 3];
}
"""
_X = [1.5, 2.5, 3.5, 4.0, 5.0, 6.0]


def _weighted(values):
    return sum(value * (place + 1) for place, value in enumerate(values))


def _expected(i):
    packed, wide = list(_X), _X[:3] + [0.0] + _X[3:] + [0.0]
    result = [
        packed[i % 6],
        packed[3 + i % 3],
        wide[4 + i % 3],
        packed[i % 6],
        wide[i % 3],
    ]
    packed[(i + 1) % 6] = 90.0
    result += [_weighted(packed), sum(packed)]
    packed[i % 6] = 50.0
    result.append(packed[3 * (i % 2) + 1] + packed[5])
    result += [_X[i % 3], 1.0 + i % 4, _X[3 + i % 2]]
    tail = [_X[5], _X[0]]
    tail[i % 2] = 7.5
    result.append(tail[0] * 100 + tail[1])
    vector = _X[:3]
    vector[i % 3] = 70.0
    result.append(_weighted(vector))
    octets = [1, 2, 3, 4]
    octets[i % 4] = 200 + i
    return [*result, _weighted(octets), _X[(i + 1) % 3], -1.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_views_of_locals_read_and_write_the_bytes_of_the_variable(tmp_path, target):
    values = kernel_values(
        tmp_path, _KERNEL, target, [("f", _X), ("f", [-1.0] * 16 * 7)], 7
    )
    expected = [value for i in range(7) for value in _expected(i)]
    assert values[1] == pytest.approx(expected, abs=1e-3)


_PACKED = """
#include <metal_stdlib>
using namespace metal;
float3 second(thread const packed_float3* p, int n) { return p[n]; }
float3 shared_one(threadgroup packed_float3* p, uint n) { return p[n]; }
void put(thread packed_float3 (&a)[2], int n) { ((thread float*)a)[n] = 5.0f; }
kernel void f(device const float3* x [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_threadgroup]]) {
    threadgroup packed_float3 g[4];
    packed_float3 a[2] = {x[0], x[1]};
    float3 w[2] = {x[0], x[1]};
    g[i % 4] = x[i];
    put(a, int(i));
    thread packed_float3* q = a;
    o[i] = second(a, int(i % 2)).x + shared_one(g, i % 4).y + q[1].z + w[0].x;
}
"""


def _translated(tmp_path, source, target):
    path = tmp_path / "k.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_metal_output_declares_the_packed_vectors_of_functions(tmp_path):
    text = _translated(tmp_path, _PACKED, "metal").replace(" *", "* ")
    for declaration in (
        "thread packed_float3*  p",
        "threadgroup packed_float3*  p",
        "thread packed_float3 a[2]",
        "threadgroup packed_float3 g[4]",
        "packed_float3 a[2] =",
        "thread packed_float3*  q",
        " float3 w[2]",
    ):
        assert declaration.replace("*  ", "* ") in text.replace("*  ", "* "), text


def test_a_program_without_pointers_to_packed_vectors_keeps_its_text(tmp_path):
    source = """
#include <metal_stdlib>
using namespace metal;
kernel void f(device packed_float3* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    packed_float3 v = x[i];
    v.x = 1.0f;
    x[i] = v;
}
"""
    assert "@packed" not in _translated(tmp_path, source, "crossgl")
    assert " float3 v" in _translated(tmp_path, source, "metal")


_OBJECTS = """
#include <metal_stdlib>
using namespace metal;
struct Item { float a; float b[3]; float4 c; };
float part(thread Item* p, int n) { return ((thread float*)p)[n] + p->b[1]; }
float part_of(thread const Item* p, int n) { return ((thread const float*)p)[n]; }
void put(thread Item* p, int n) { ((thread float*)p)[n] = 30.0f; p->c.x += 1.0f; }
void fill(thread float* q, int n) { for (int k = 0; k < n; ++k) q[k] += float(k); }
float grown(thread float* q, int n) { q[0] += 1.0f; return q[n]; }
void grow(thread Item& p) { p.a += 1.0f; p.c.y = p.b[2] * 2.0f; }
float lane(thread float4* v, int n) { return ((thread float*)v)[n]; }
float shared_part(threadgroup Item& p, int n) { return ((threadgroup float*)&p)[n] + p.c.w; }
float shared_lane(threadgroup Item* p, int n) { return ((threadgroup float*)p)[n]; }
float after_growth(float4 v, int n) { return grown((thread float*)&v, n); }
kernel void f(device const float* x [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    Item s;
    s.a = x[0]; s.b[0] = x[1]; s.b[1] = x[2]; s.b[2] = x[3]; s.c = float4(x[4], x[5], x[6], x[7]);
    int n = int(i % 8);
    o[16 * i] = part(&s, n);
    o[16 * i + 1] = part_of(&s, 7 - n);
    put(&s, n);
    o[16 * i + 2] = s.a + s.b[0] * 2 + s.b[1] * 3 + s.b[2] * 4 + s.c.x * 5 + s.c.y * 6 + s.c.z * 7 + s.c.w * 8;
    float4x4 m = float4x4(1.0f);
    fill((thread float*)&m, 16);
    o[16 * i + 3] = m[n % 4][n / 2];
    float3x3 m3 = float3x3(x[0]);
    fill((thread float*)&m3, 12);
    o[16 * i + 4] = m3[n % 3][n % 3];
    float words[8] = {x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]};
    grow(*(thread Item*)words);
    o[16 * i + 5] = words[0] * 100 + words[5];
    float4 v = float4(x[0], x[1], x[2], x[3]);
    o[16 * i + 6] = lane(&v, n % 4);
    o[16 * i + 7] = after_growth(v, n % 4);
    float r = grown((thread float*)&v, n % 4);
    o[16 * i + 8] = r + v.x * 10;
    thread Item* q = &s;
    o[16 * i + 9] = ((thread float*)q)[n] + q->c.x;
    threadgroup Item t;
    t = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[16 * i + 10] = shared_part(t, 1);
    o[16 * i + 11] = shared_lane(&t, 6);
    o[16 * i + 12] = ((threadgroup float*)&t)[7];
}
"""
_Y = [1.5, 2.5, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]


def _expected_objects(i):
    item = list(_Y)
    result = [item[i] + item[2], item[7 - i]]
    item[i] = 30.0
    item[4] += 1.0
    result.append(_weighted(item))
    filled = [float(k % 5 == 0) + k for k in range(16)]
    result.append(filled[4 * (i % 4) + i // 2])
    # Each column of three takes the bytes of four.
    result.append(_Y[0] + 5 * (i % 3))
    result.append((_Y[0] + 1.0) * 100 + _Y[3] * 2.0)
    grown = [_Y[0] + 1.0, *_Y[1:4]]
    result += [_Y[i % 4], grown[i % 4], grown[i % 4] + grown[0] * 10]
    result.append(item[i] + item[4])
    return [*result, item[1] + item[7], item[6], item[7], -1.0, -1.0, -1.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_functions_read_and_write_the_bytes_of_objects_they_are_given(tmp_path, target):
    values = kernel_values(
        tmp_path, _OBJECTS, target, [("f", _Y), ("f", [-1.0] * 16 * 8)], 8
    )
    expected = [value for i in range(8) for value in _expected_objects(i)]
    assert values[1] == pytest.approx(expected, abs=1e-3)


_PARTS = """
#include <metal_stdlib>
using namespace metal;
struct Mixed { float3 a; float b; half2 h; uchar4 u; };
struct Pair { uint k; ushort2 s[2]; };
kernel void f(device const uint* x [[buffer(0)]], device uint* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint s[8];
    for (int k = 0; k < 8; k++) s[k] = x[k];
    Pair t;
    t.k = x[0]; t.s[0] = ushort2(x[1], x[2]); t.s[1] = ushort2(x[3]);
    thread Mixed* m = (thread Mixed*)s;
    (*(thread Mixed*)s).h = half2(1, 2);
    ((thread Mixed*)s)->a.zx = float2(5, 6);
    ((thread Mixed*)s)->a.y = 0.5f;
    ((thread Mixed*)s)->a.y += 2.0f;
    m->u.xy = uchar2(1, 2);
    m->u.wz += uchar2(3, 4);
    ((thread uchar4*)&t)[i % 3].xz = uchar2(uchar(i), 77);
    ((thread uchar4*)&t)[1][i % 4] = 9;
    ((thread ushort2*)&t)[i % 2].yx += ushort2(1, 2);
    for (int k = 0; k < 8; k++) o[12 * i + k] = s[k];
    o[12 * i + 8] = t.k;
    o[12 * i + 9] = t.s[0].x + 65536 * t.s[0].y;
    o[12 * i + 10] = t.s[1].x + 65536 * t.s[1].y;
}
"""
_WORDS = [100007 * k + 3 for k in range(8)]


def _expected_parts(i):
    words = bytearray(struct.pack("<8I", *_WORDS))
    struct.pack_into("<3f", words, 0, 6.0, 2.5, 5.0)
    struct.pack_into("<2e", words, 20, 1.0, 2.0)
    words[24:26] = bytes([1, 2])
    words[27] = (words[27] + 3) & 255
    words[26] = (words[26] + 4) & 255
    low = [word & 0xFFFF for word in _WORDS]
    pair = bytearray(struct.pack("<I4H", _WORDS[0], low[1], low[2], low[3], low[3]))
    pair[4 * (i % 3)] = i
    pair[4 * (i % 3) + 2] = 77
    pair[4 + i % 4] = 9
    first, second = struct.unpack_from("<2H", pair, 4 * (i % 2))
    grown = ((first + 2) & 0xFFFF, (second + 1) & 0xFFFF)
    struct.pack_into("<2H", pair, 4 * (i % 2), *grown)
    return [*struct.unpack("<8I", words), *struct.unpack("<3I", pair), 0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_writes_to_components_of_a_view_keep_the_other_bytes(tmp_path, target):
    values = kernel_values(
        tmp_path, _PARTS, target, [("I", _WORDS), ("I", [0] * 12 * 12)], 12
    )
    assert values[1] == [value for i in range(12) for value in _expected_parts(i)]


def test_a_view_of_an_element_that_may_go_on_is_refused(tmp_path):
    source = """
#include <metal_stdlib>
using namespace metal;
float lane(thread float2* v, uint n) { return ((thread float*)v)[n]; }
kernel void f(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float2 v[2] = {float2(i), float2(1)};
    o[i] = lane(&v[0], i);
}
"""
    with pytest.raises(ValueError):
        _translated(tmp_path, source, "wgsl")
