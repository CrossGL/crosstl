WGSL output converts an integer coordinate of a filtered texture lookup, such as HLSL `tex.Sample(samp, int2(1, 2))` or
CrossGL `textureLod(tex, ivec2(1, 2), 0.0)`, to `f32`. It used to pass the coordinate on unchanged, which WGSL compilers
reject. The layer of an array texture is taken from the converted coordinate (#3552).
