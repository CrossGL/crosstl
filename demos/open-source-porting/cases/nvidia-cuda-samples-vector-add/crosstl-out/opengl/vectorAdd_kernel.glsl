#version 430 core
#ifdef VULKAN
#define CROSSGL_BINDING(s, vulkan, opengl) set = s, binding = vulkan
#else
#define CROSSGL_BINDING(s, vulkan, opengl) binding = opengl
#endif
layout(std430, binding = 0) readonly buffer ABuffer { float A[]; };
layout(std430, binding = 1) readonly buffer BBuffer { float B[]; };
layout(std430, binding = 2) buffer CBuffer { float C[]; };
// Constant Buffers
layout(std140, CROSSGL_BINDING(0, 3, 0)) uniform vectorAdd_numElements_Args {
    int vectorAdd_numElements_Args_numElements;
};
// Compute Shader
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if ((i < vectorAdd_numElements_Args_numElements)) {
        C[i] = (A[i] + B[i]);
    }
}
