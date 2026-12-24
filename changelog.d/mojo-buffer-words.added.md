Mojo output binds buffers whose elements Mojo would lay out differently, instead of refusing them: HLSL
`StructuredBuffer<float3>` and `{ float a; float3 b; }`, std430 `{ vec3 a; float b; }` and Metal `packed_float3`
buffers. The kernel receives their 32-bit words and reads and writes each value at the offsets the source declares.
