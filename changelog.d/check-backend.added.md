`crosstl.check(source, backend="opencl")` accepts OpenCL built-ins such as
`get_fence` without generating code. The optional backend name or alias
selects the same declarations as translation (#2272).
