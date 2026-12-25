#include <metal_stdlib>
using namespace metal;
// The fixed-width integer functions (MSL 3.2 section 6.13) of 8-, 16- and 32-bit scalars and of vectors.
#define ROW(T, at)                                   \
    {                                                \
        T x = T(p);                                  \
        T y = T(q);                                  \
        T z = T(r);                                  \
        o[base + at] = uint(int(absdiff(x, y)));     \
        o[base + at + 1u] = uint(int(addsat(x, y))); \
        o[base + at + 2u] = uint(int(hadd(x, y)));   \
        o[base + at + 3u] = uint(int(madhi(x, y, z))); \
        o[base + at + 4u] = uint(int(madsat(x, y, z))); \
        o[base + at + 5u] = uint(int(mulhi(x, y)));  \
        o[base + at + 6u] = uint(int(rhadd(x, y)));  \
        o[base + at + 7u] = uint(int(rotate(x, y))); \
        o[base + at + 8u] = uint(int(subsat(x, y))); \
    }

kernel void fixed_width_functions(device const uint* a [[buffer(0)]], device uint* o [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) {
    uint p = a[i];
    uint q = a[i + 64u];
    uint r = a[(i + 17u) % 64u];
    uint base = 60u * i;
    ROW(int, 0u)
    ROW(uint, 9u)
    ROW(short, 18u)
    ROW(ushort, 27u)
    ROW(char, 36u)
    ROW(uchar, 45u)
    int3 v = addsat(int3(int(p), int(q), int(r)), int3(int(q), int(r), int(p)));
    short2 w = subsat(short2(short(p), short(q)), short2(short(q), short(r)));
    uint4 h = mulhi(uint4(p, q, r, p), uint4(q));
    o[base + 54u] = uint(v.y);
    o[base + 55u] = uint(v.z);
    o[base + 56u] = uint(int(w.y));
    o[base + 57u] = h.z;
    o[base + 58u] = mad24(p & 0xFFFFFFu, q & 0xFFFFFFu, r);
    o[base + 59u] = uint(mul24(int(p) >> 8u, int(q) >> 8u));
}
