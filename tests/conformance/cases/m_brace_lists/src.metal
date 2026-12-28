#include <metal_stdlib>
using namespace metal;
// Hazard H16: C++ brace elision. Structures and arrays take values from the enclosing list. A vector has its own
// braces. The missing fields and lanes are zero.
struct Pair { float a; float2 b; };
struct Table { Pair rows[2]; int n; float tail[3]; };
constant Pair FLAT = {1.0, {2.0, 3.0}};
constant Table LINE = {1.0, {2.0, 3.0}, 4.0, {5.0}};
Pair make(float x) { return {x, {2.0, x}}; }
kernel void hazard(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    float x = src[2 * i], y = src[2 * i + 1];
    Pair flat = {x, {y, x + y}};
    Pair copied = Pair{flat};
    Pair assigned;
    assigned = {y, float2(x, 1.0)};
    Table table = {flat, make(y), 7, {x, y}};
    Table cut = {{{x}, {y, {x}}}};
    float4 mixed = float4(float2(x, y), 3.0, 4.0);
    float3 padded = float3{x, y};
    float3 one = float3{y};
    float2 points[2] = {{x, y}, {y}};
    uint o = 8 * i;
    dst[o + 0] = flat.a + 2.0 * flat.b.x + 4.0 * flat.b.y;
    dst[o + 1] = copied.a + 2.0 * copied.b.x + 4.0 * copied.b.y;
    dst[o + 2] = assigned.a + 2.0 * assigned.b.x + 4.0 * assigned.b.y;
    dst[o + 3] = table.rows[1].a + 2.0 * table.rows[1].b.x + 4.0 * table.rows[1].b.y + table.n + 8.0 * table.tail[1] + 16.0 * table.tail[2];
    dst[o + 4] = cut.rows[0].a + 2.0 * cut.rows[0].b.x + 4.0 * cut.rows[1].b.x + 8.0 * cut.rows[1].b.y + cut.n + cut.tail[0];
    dst[o + 5] = mixed.x + 2.0 * mixed.y + 4.0 * mixed.z + 8.0 * mixed.w + 16.0 * padded.y + 32.0 * padded.z;
    dst[o + 6] = one.x + 2.0 * one.y + 4.0 * one.z + 8.0 * points[1].x + 16.0 * points[1].y;
    dst[o + 7] = FLAT.b.y * x + LINE.rows[1].b.x * y + LINE.rows[1].b.y + LINE.n + LINE.tail[2];
}
