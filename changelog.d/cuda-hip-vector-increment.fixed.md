CUDA and HIP output writes `++` and `--` of a vector, which CUDA's vector types do
not have, as a helper that steps each component in place. `matrix[i]++` now changes
the matrix instead of a copy of its column.
