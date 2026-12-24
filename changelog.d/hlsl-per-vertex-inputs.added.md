GLSL's `pervertexEXT` fragment inputs, and SPIR-V's `PerVertexKHR` ones,
translate to HLSL, as `nointerpolation` inputs read with `GetAttributeAtVertex`.
They were refused. A call of `GetAttributeAtVertex` with a variable index, which
DXC rejects, selects among the three vertices.
