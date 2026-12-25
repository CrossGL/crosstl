#include <metal_stdlib>
using namespace metal;

// The shifts of a SIMD-group that take the vacant lanes from a second value, over the whole group and over segments
// of four lanes.
kernel void hazard(device const int *inp [[buffer(0)]], device int *outp [[buffer(1)]],
                   uint i [[thread_position_in_grid]], uint w [[threads_per_simdgroup]]) {
    int x = inp[i];
    int2 pair = int2(x, x + 1);
    outp[8 * i] = simd_shuffle_and_fill_down(x, x + 1000, ushort(3));
    outp[8 * i + 1] = simd_shuffle_and_fill_up(x, x + 1000, ushort(3));
    outp[8 * i + 2] = simd_shuffle_and_fill_down(x, x + 1000, ushort(1), ushort(4));
    outp[8 * i + 3] = simd_shuffle_and_fill_up(x, x + 1000, ushort(1), ushort(4));
    outp[8 * i + 4] = simd_shuffle_and_fill_down(pair, pair + 1000, ushort(2)).y;
    outp[8 * i + 5] = simd_shuffle_and_fill_down(x, x + 1000, ushort(0));
    outp[8 * i + 6] = simd_shuffle_and_fill_down(x, x + 1000, ushort(4), ushort(4));
    outp[8 * i + 7] = int(w);
}
