A `static_assert` in a CUDA or HIP function is checked with the values and the types that C++ gives its constants. `constexpr unsigned N = 1; static_assert(N > -1);` was accepted, although `-1` becomes unsigned there.
A constant with a narrow type, such as `constexpr unsigned char N = 257;`, has its converted value there and as an array size.
The value of a template parameter keeps its declared type there: `constexpr auto M = N;` has 2 bytes for `template <unsigned short N>`. `c ? a : b` has the common type of both sides, also for a variable whose value is not known.
A HIP program that calls a `constexpr` function with parameters for a constant no longer stops the importer with an `AttributeError`.
The code that is made from such a template has the same types: `sizeof(N)` and `sizeof(M)` in it are 2 as well, where a kernel stored 4. `sizeof(-x)` is the size of the promoted value.
A `static_assert` that reads a `volatile` variable is refused.
