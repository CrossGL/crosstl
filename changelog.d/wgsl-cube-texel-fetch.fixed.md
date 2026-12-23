WGSL output refuses `texelFetch` and `texelFetchOffset` on cube and cube array
textures with a diagnostic that names the texture. It used to write a
`textureLoad` call that WGSL does not define (#3551).
