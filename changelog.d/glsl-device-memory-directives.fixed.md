GLSL shaders with varying locations keep device memory declarations visible to every stage, including compute kernels reading pointers from Metal argument buffers.
