CUDA and HIP output place the members of a storage buffer marked `@buffer_layout(metal)` or
`@buffer_layout(hlsl_structured)` at the offsets of that layout. A Metal `{ float3 a; float b; }` or an HLSL
`{ float3 a; float4 b; }` buffer was declared unchanged and read at other bytes than the host wrote; it is now read and
written as 32-bit words. A misplaced element the words cannot carry is refused.
