SPIR-V output accepts a function that takes a ray query, which it refused, and uses the caller's query in it.
Slang output passes ray queries `inout` and accepts GLSL's `rayQueryEXT`, and HLSL and Slang name the transform reads
`CommittedObjectToWorld3x4`. SPIR-V and OpenGL output read `CommittedWorldToObject4x3()` as the transpose, OpenGL
output no longer writes `inout rayQueryEXT`, and SPIR-V and Slang read the corners of the hit triangle.
