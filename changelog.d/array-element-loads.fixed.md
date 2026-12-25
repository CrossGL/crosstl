HLSL and Slang output reads `.Load(i)` of a structured buffer of arrays, such
as `StructuredBuffer<float[2]>`, through the structure that wraps the array.
Both compilers used to reject the call.
