HLSL and GLSL output translates pointers cast to another element type that it refused, such as writes through
`(device ushort*)words`, views as structures, matrices or `half` vectors, and views passed to helper functions.
Views of buffers as `uchar4`, `short2`, `half4` and other vectors of 8- and 16-bit elements read the wrong bytes in
HLSL and GLSL without an error, and so did compound writes to some components of a view
(`((device ushort4*)words)[i].zw += v`) in SPIR-V, WGSL and Slang; both are fixed. SPIR-V output refuses the
remaining pointers it cannot follow instead of reading the buffer's own elements.
