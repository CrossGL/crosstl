Metal constant initializers now look up only the local types named by `decltype`, avoiding repeated copies of all visible declarations in large kernels.
