WGSL output replicates a scalar that is compared with a vector: `v > 1` on a
`uint2` becomes `v > vec2<u32>(1)`. It was written as `v > 1`, which WGSL
rejects.
