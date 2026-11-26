Slang input now gives a typed storage texture declared without a format the format slangc 2026.20 infers from its
element type (`RWTexture2D<uint>` is `r32ui`, `RWTexture2D<unorm float4>` is `rgba8`), imports a separate `Texture*`
as a CrossGL texture instead of a combined sampler, and imports `sinpi`, `cospi` and `tanpi` as `sin`, `cos` and `tan`
of `pi * x`. Slang output writes CrossGL texel buffers (`samplerBuffer` `texelFetch`, `imageBuffer`
`imageLoad`/`imageStore`) as `Buffer<T>` and `RWBuffer<T>`, and a matrix `select()` multiplied by a vector or a
matrix as `mul()` instead of `*` (#5191).
