CUDA, HIP and OpenCL sources read `(N) - 1` as a subtraction when `N` is a variable, a constant or an enumerator, and `(T)*p` and `(T)-x` as conversions when `T` is a type parameter of the template.
