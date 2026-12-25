
struct Option_uint {
    bool is_some;
    uint value;
};
RWStructuredBuffer<uint> prime_indices : register(u0);
uint Option_uint_unwrap_or(Option_uint value, uint other);

Option_uint collatz(uint n);

uint Option_uint_unwrap_or(Option_uint value, uint other) {
    return (value.is_some ? value.value : other);
}

Option_uint collatz(uint n) {
    uint i = 0;
    if (n == 0) {
        Option_uint __crossgl_struct_return_0;
        __crossgl_struct_return_0.is_some = false;
        __crossgl_struct_return_0.value = 0u;
        return __crossgl_struct_return_0;
    }
    while ((n != 1)) {
        if ((n % 2) == 0) {
            n = (n / 2);
        } else {
            if (n >= 1431655765) {
                Option_uint __crossgl_struct_return_1;
                __crossgl_struct_return_1.is_some = false;
                __crossgl_struct_return_1.value = 0u;
                return __crossgl_struct_return_1;
            }
            n = ((3 * n) + 1);
        }
        i += 1;
    }
    Option_uint __crossgl_struct_return_2;
    __crossgl_struct_return_2.is_some = true;
    __crossgl_struct_return_2.value = i;
    return __crossgl_struct_return_2;
}

// Compute Shader
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    uint index = uint(id.x);
    prime_indices[index] = Option_uint_unwrap_or(collatz(prime_indices[index]), 4294967295u);
}
