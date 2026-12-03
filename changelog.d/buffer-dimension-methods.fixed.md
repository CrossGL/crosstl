`b.length()` and `b.GetDimensions(count, stride)` on a structured buffer that
OpenGL, SPIR-V or HLSL output stores as 32-bit words now report elements and
the declared stride, like `buffer_dimensions`. Before, they counted words (three
per HLSL `float3`) and reported a 4-byte stride (#3808).
