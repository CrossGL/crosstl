"""Two kernels of one file may give one name to buffers of different types, which a helper reads through a pointer."""

CUDA = """
template <typename T> __device__ void put(T* buffer, T value, int at) { buffer[at] = value; }
__device__ unsigned pair(const uint8_t* bytes, int at) {
  return bytes[at] + 256u * *(const uint16_t*)(bytes + 2);
}
extern "C" __global__ void bytes(uint8_t* buffer, uint8_t value) { put(buffer, value, 5); }
extern "C" __global__ void floats(int unused, float* buffer, float value) { put(buffer, value, 1); }
extern "C" __global__ void first(const uint8_t* source, uint32_t* result) { result[0] = pair(source, 0); }
extern "C" __global__ void second(uint32_t* result, const uint32_t* source) {
  result[1] = pair((const uint8_t*)source, 1);
}
"""
