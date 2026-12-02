HLSL output writes a GLSL or SPIR-V fragment interlock critical section as rasterizer-ordered views: every buffer
block or image the section reaches becomes a `RasterizerOrderedByteAddressBuffer` or `RasterizerOrderedTexture*`,
and `beginInvocationInterlockARB()`/`endInvocationInterlockARB()` are dropped; before, the calls were refused.
`interpolateAtSample`, `interpolateAtCentroid` and `interpolateAtOffset` become `EvaluateAttributeAtSample`,
`EvaluateAttributeCentroid` and `EvaluateAttributeSnapped`, whose `float2` offset is now converted to the 4-bit
sixteenths of a pixel HLSL takes instead of being truncated to `int2`. An `int` `gl_Layer` or `gl_ViewportIndex`
fragment input is read through a `uint` parameter, as DXIL requires.
