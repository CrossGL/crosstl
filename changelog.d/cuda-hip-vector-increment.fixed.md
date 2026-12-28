CUDA and HIP output writes `++` and `--` of a vector, which CUDA's vector types do
not have, as a helper that steps each component in place. `matrix[i]++` now changes
the matrix instead of a copy of its column. `v.xy++` steps those components of `v`.

HLSL import writes `++` and `--` of a matrix row (`m[1]++`) or of several matrix
elements to the matrix, where the output stepped a copy of the row. A postfix step
whose old value is used is refused.
