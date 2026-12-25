Wave and quad operations on vectors in CUDA and HIP output work on each component. They passed the vector to shuffles that take scalars only, which did not compile.
