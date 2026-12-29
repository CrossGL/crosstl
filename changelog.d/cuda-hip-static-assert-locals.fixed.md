A `static_assert` in a CUDA or HIP function may name constants of the function, such as `constexpr int N = 4; static_assert(N % 2 == 0, "even");`. It was refused.
