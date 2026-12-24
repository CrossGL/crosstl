
#include <metal_stdlib>
using namespace metal;

struct Option_uint {
    bool is_some;
    uint value;
};
uint Option_uint_unwrap_or(Option_uint value, uint other) {
    return value.is_some ? value.value : other;
}

Option_uint collatz(uint n) {
    uint i = 0;
    if (n == 0) {
        return Option_uint{false, 0u};
    }
    while (n != 1) {
        if (n % 2 == 0) {
            n = n / 2;
        } else {
            if (n >= 1431655765) {
                return Option_uint{false, 0u};
            }
            n = 3 * n + 1;
        }
        i += 1;
    }
    return Option_uint{true, i};
}

// Compute Shader
kernel void kernel_main_cs(uint3 id [[thread_position_in_grid]], device uint* prime_indices [[buffer(0)]]) {
    uint index = uint(id.x);
    prime_indices[index] = Option_uint_unwrap_or(collatz(prime_indices[index]), 4294967295u);
}
