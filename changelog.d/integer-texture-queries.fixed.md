Slang and WGSL output divide the size and the counts of a texture as integers where the source does, also when a float
takes the result. Slang output converts integer texels, atomics and byte reads to the floats that take them.
