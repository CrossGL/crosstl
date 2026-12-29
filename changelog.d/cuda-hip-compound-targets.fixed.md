CUDA and HIP output evaluate the target of a vector compound assignment once: `a[i++] += v` moved `i` twice (#6409).
