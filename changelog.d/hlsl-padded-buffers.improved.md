- HLSL output keeps typed structured buffers for Metal and std430 elements that HLSL would lay out differently, such as
  `struct { float a; float3 b; }` or a buffer of `float3`. The element type declares the padding, where it used to be
  `uint` words with a bit cast per access. Elements with `half`, 16-bit and 64-bit members, `row_major` matrices and
  unions translate now; they were refused.
- Compound assignments to `half` members of structured buffers translate in HLSL output when the index is a conversion,
  such as `items[uint(i)].x *= 2.0h`.
- The host interface of a project package describes such elements, and other HLSL structured-buffer elements with
  vectors, matrices, nested structures, doubles or 16-bit members, with the offset of every member.
- Arrays of `StructuredBuffer<vec3>` and similar CrossGL buffers have the std430 stride in HLSL output, like single
  buffers.
