HLSL and Slang vertex shaders that read `SV_VertexID`, such as fullscreen triangles, now translate to WebGL. WebGL 2 draws take no base vertex, so the output reads `gl_VertexID`.
