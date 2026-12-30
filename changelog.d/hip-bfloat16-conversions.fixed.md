HIP now knows the bfloat16 conversions of its header, such as `__float2bfloat16`, and both CUDA and HIP the ones between
the bits and the value, `__ushort_as_bfloat16` and `__bfloat16_as_ushort`.
