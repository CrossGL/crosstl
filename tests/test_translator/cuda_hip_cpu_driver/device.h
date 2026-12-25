// The declarations of the CUDA and HIP headers that the test kernels use, for a C++ compiler.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#define __global__
#define __device__
#define __host__
#define __constant__
#define __shared__ static
#define __launch_bounds__(...)
typedef unsigned int uint;
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct uint3 { uint x, y, z; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static uint3 gridDim, blockDim, blockIdx, threadIdx;
extern "C" void crosstl_place_thread(const uint* grid, const uint* size, const uint* block, const uint* thread) {
    memcpy(&gridDim, grid, 12);
    memcpy(&blockDim, size, 12);
    memcpy(&blockIdx, block, 12);
    memcpy(&threadIdx, thread, 12);
}
