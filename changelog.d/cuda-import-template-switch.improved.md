CUDA and HIP imports reuse the template parameter matcher within each specialization and skip collecting names across a shader when no switch declaration can reach another case.
