CUDA and HIP output pass a pointer that a function changes, `thread float*& p` in Metal, by reference. The caller kept its old pointer before.
