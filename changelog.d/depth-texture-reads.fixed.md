Slang and WGSL output read depth textures with `texelFetch`. Slang refused it, and WGSL used the single value as a
vector. Slang output also declares functions that return nested arrays, and counts the levels of a texture that is
bound apart from its sampler.
