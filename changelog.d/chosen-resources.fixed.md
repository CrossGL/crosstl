- Metal textures, samplers and images kept in local variables or arrays, chosen with `?:`, returned by a function or
  assigned again (`texture2d<float> t = near ? a : b;`) translate to HLSL, SPIR-V, GLSL, WGSL and Slang, where they were
  refused or written as code that no compiler accepts. In a fragment shader both textures are sampled when the choice
  can differ between pixels, so the mip level stays the right one.
- Slang output accepts a conditional between depth comparisons where a vector is expected.
