CUDA and HIP output assigns a whole array, as WGSL programs do with `tile = array<f32, 16>()`, with a loop or element by element instead of refusing it.
