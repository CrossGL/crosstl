HLSL input: the offset of `EvaluateAttributeSnapped` counts sixteenths of a pixel in every target, a `tbuffer` with a
register translates to GLSL, and `WaveMultiPrefixCountBits` translates to SPIR-V. HLSL output accepts wave votes used
as numbers and scalar wave results stored in vectors.
