#version 430 core
#extension GL_ARB_gpu_shader_int64 : require
layout(std430, binding = 0) buffer frontBuffer { int front[]; };
layout(std430, binding = 1) buffer backBuffer { int back[]; };
shared int shared_[1024];
// Constant Buffers
layout(std140, binding = 2) uniform reduce_Args {
    uint64_t length;
    int zero_elem;
};
int op(int lhs, int rhs);

int read_local(int shared_1[1024], uint count, int zero, uint i);

uint zmin(uint a, uint b);

int op(int lhs, int rhs) {
    return min(lhs, rhs);
}

int read_local(int shared_1[1024], uint count, int zero, uint i) {
    return ((i < count) ? shared_1[i] : zero);
}

uint zmin(uint a, uint b) {
    return ((a < b) ? a : b);
}

// Compute Shader
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint lid = gl_LocalInvocationID.x;
    uint lsi = gl_WorkGroupSize.x;
    uint wid = gl_WorkGroupID.x;
    uint wsi = gl_NumWorkGroups.x;
    uint wg_stride = (lsi * 2);
    uint valid_count = zmin(wg_stride, (uint(length) - (wid * wg_stride)));
    for (uint cgl_k = gl_LocalInvocationIndex; (cgl_k < valid_count); cgl_k += ((gl_WorkGroupSize.x * gl_WorkGroupSize.y) * gl_WorkGroupSize.z)) {
        shared_[cgl_k] = front[((wid * wg_stride) + cgl_k)];
    }
    memoryBarrierBuffer();
    barrier();
    memoryBarrierBuffer();
    barrier();
    for (uint i = lsi; (i != 0); i = (i / 2)) {
        if ((lid < i)) {
            shared_[lid] = op(read_local(shared_, valid_count, zero_elem, lid), read_local(shared_, valid_count, zero_elem, (lid + i)));
        }
        barrier();
    }
    if ((lid == 0)) {
        back[wid] = shared_[0];
    }
}
