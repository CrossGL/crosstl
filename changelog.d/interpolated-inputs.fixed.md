- A function that interpolates its own parameter, as HLSL allows, was written into GLSL as it is, which no GLSL compiler
  accepts, and was refused in SPIR-V. It interpolates the fragment shader's input now.
- `interpolateAtCentroid(uv.y)` in GLSL output before version 4.60 did not compile.
- HLSL output read a `nointerpolation` input through `EvaluateAttributeCentroid`, which DXC refuses.
- Metal output joined the members of a GLSL interface block with locations by their names. It joins them by their
  locations, so that a fragment function works with a vertex function that has other names or no block.
