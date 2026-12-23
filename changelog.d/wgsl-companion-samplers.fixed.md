WGSL output no longer declares an extra `<texture>_sampler` for a separate
texture, or for a texture that is only sampled with an explicit sampler. The
bindings after it move down to fill the gap (#5449).
