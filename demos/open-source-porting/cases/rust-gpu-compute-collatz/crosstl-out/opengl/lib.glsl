#version 430 core
struct Option_uint {
    bool is_some;
    uint value;
};

layout(std430, binding = 0) buffer prime_indicesBuffer { uint prime_indices[]; };
uint Option_uint_unwrap_or(Option_uint value, uint other);

Option_uint collatz(uint n);

uint Option_uint_unwrap_or(Option_uint value, uint other) {
    return (value.is_some ? value.value : other);
}

Option_uint collatz(uint n) {
    uint i = 0;
    if ((n == 0)) {
        return Option_uint(false, 0u);
    }
    while ((n != 1)) {
        if (((n % 2) == 0)) {
            n = (n / 2);
        } else {
            if ((n >= 1431655765)) {
                return Option_uint(false, 0u);
            }
            n = ((3 * n) + 1);
        }
        i = (i + 1);
    }
    return Option_uint(true, i);
}

// Compute Shader
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
void main() {
    uint index = uint(gl_GlobalInvocationID.x);
    prime_indices[index] = Option_uint_unwrap_or(collatz(prime_indices[index]), 4294967295u);
}
