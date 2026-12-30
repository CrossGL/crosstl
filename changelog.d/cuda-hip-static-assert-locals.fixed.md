A `static_assert` in a CUDA or HIP function is checked with the values and the types that C++ gives its constants. `constexpr unsigned N = 1; static_assert(N > -1);` was accepted, although `-1` becomes unsigned there.
A constant with a narrow type, such as `constexpr unsigned char N = 257;`, has its converted value there and as an array size.
A HIP program that calls a `constexpr` function with parameters for a constant no longer stops the importer with an `AttributeError`.
