CUDA and HIP output writes bit operations between whole vectors, such as `(a ^ (a << 2)) & b`, as functions, since those languages have no such operators for their vector types.
