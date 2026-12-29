A SPIR-V call that spells the type arguments of a generic function, such as `push<int>(stack, 5)`, keeps what the function writes to its `inout` and `out` parameters. The writes were lost.
