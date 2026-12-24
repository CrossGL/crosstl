Ray query object and world matrices reach HLSL output under the names DXC has,
and the `4x3` forms of HLSL input reach GLSL and SPIR-V. HLSL output refuses the
vertex positions of a hit triangle, which DXR cannot read.
