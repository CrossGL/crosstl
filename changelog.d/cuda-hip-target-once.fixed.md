CUDA and HIP output evaluate the target of a vector or swizzle assignment once: `b[i++] += v` and `b[i++].yx = v` ran
`i++` two to four times and wrote other elements. When the value changes the index or the old value that the target
reads, as in `b[i] += f(i, b)` with `inout` parameters, they are read in the order of the source language. A floating
`%=` and a `precise` `*=` whose target has a side effect are translated instead of refused (#6333).
