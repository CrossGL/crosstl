// HLSL converts between bool and numbers without a cast, as C++ does ([conv.bool], [conv.prom]): any nonzero number is
// true where a condition or a bool is needed, and a bool is 0 or 1, an int, where a number is needed.
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u1);
static const uint LUT[2] = {40, 50};
bool odd(uint value) { return value & 1; }
uint above(uint value, uint bound) { return value > bound; }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = src[id.x];
    uint base = id.x * 8;
    bool high = x & 0x80000000;
    uint steps = 0;
    for (uint rest = x & 0xffff; rest; rest >>= 1) steps += rest & 1 ? 2 : 1;
    while (steps >> 4) steps -= 3 + high;
    dst[base] = steps;
    dst[base + 1] = (x & 6) && (x - 1) ? x : !x;
    dst[base + 2] = (x > 100) + (x > 1000) * 2 - high;
    dst[base + 3] = LUT[x > 1000] << odd(x);
    dst[base + 4] = above(x, 7) + max(high, x & 3);
    dst[base + 5] = -high ^ (odd(x) == 1);
    float scaled = 0.5 * odd(x) + high;
    dst[base + 6] = asuint(scaled);
    bool any_set = false;
    any_set |= x & 24;
    if (!(x & 32) || scaled) any_set = !any_set;
    dst[base + 7] = any_set;
}
