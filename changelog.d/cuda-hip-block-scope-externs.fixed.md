CUDA and HIP input reads the module's variable where a function body declares it again with `extern __constant__`,
`extern __device__` or `extern __managed__`. The declaration used to import as a second variable, so Metal output read
an uninitialized local array. One that names no variable of the program is refused (#3658).
