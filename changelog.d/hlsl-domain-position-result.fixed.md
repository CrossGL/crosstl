HLSL output gives a domain entry's `float4` result the `SV_Position` semantic, as a vertex entry's already has: a
Metal post-tessellation `vertex float4` function and a CrossGL tessellation evaluation entry return the clip-space
position. Members of hull and domain interface structures that carry only `@location(N)` take `TEXCOORD<N>`, as
vertex outputs and pixel inputs do, so hull and domain signatures link by location. Before, DXC rejected the domain
entry because an output had no semantic.
