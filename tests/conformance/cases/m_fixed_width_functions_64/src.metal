#include <metal_stdlib>
using namespace metal;
// The fixed-width integer functions (MSL 3.2 section 6.13) of 64-bit scalars.
#define PUT(at, value)                        \
    {                                         \
        ulong bits = ulong(value);            \
        o[base + at] = uint(bits);            \
        o[base + at + 1u] = uint(bits >> 32u); \
    }
#define ROW(T, at)                    \
    {                                 \
        T x = T(p);                   \
        T y = T(q);                   \
        T z = T(r);                   \
        PUT(at, absdiff(x, y))        \
        PUT(at + 2u, addsat(x, y))    \
        PUT(at + 4u, hadd(x, y))      \
        PUT(at + 6u, madhi(x, y, z))  \
        PUT(at + 8u, madsat(x, y, z)) \
        PUT(at + 10u, mulhi(x, y))    \
        PUT(at + 12u, rhadd(x, y))    \
        PUT(at + 14u, rotate(x, y))   \
        PUT(at + 16u, subsat(x, y))   \
    }

kernel void fixed_width_functions_64(device const uint* a [[buffer(0)]], device uint* o [[buffer(1)]],
                                     uint i [[thread_position_in_grid]]) {
    ulong p = (ulong(a[i]) << 32u) | ulong(a[i + 64u]);
    ulong q = (ulong(a[(i + 31u) % 64u]) << 32u) | ulong(a[(i + 5u) % 64u]);
    ulong r = (ulong(a[(i + 17u) % 64u]) << 32u) | ulong(a[(i + 3u) % 64u]);
    uint base = 36u * i;
    ROW(long, 0u)
    ROW(ulong, 18u)
}
